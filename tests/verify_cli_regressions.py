#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-end synthetic CLI regression tests for rattle_llm_cli.

Covers:
  1. Non-32-aligned F32 / F16 / mixed Qwen3 models across --ref, -t 1, -t 4 batched,
     --batch-size 0, --no-batch-prefill, and --stream (protects src/pool.rt against
     unconditional Q8 activation quantization regressions), plus non-aligned quantized rejection.
  2. Wrong-type (INT32 / UINT64 / STRING) attention.{key,value}_length and general.alignment
     metadata fail-closed rejection on inspect, generate, and bench for both Qwen2 and Qwen3,
     while preserving valid Qwen3 key-only and Qwen2 omitted-length configs.
  3. Non-finite (NaN / +Inf / -Inf) logits fail-closed parity and deterministic lowest-index
     tie-breaking across --ref, -t 1, -t 4, --dump-logits, and --stream.
"""

import argparse
import math
import os
import struct
import subprocess
import tempfile

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
GGUF_ALIGN = 32

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q6_K = 14


def gpt2_byte_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_TO_UNI = gpt2_byte_to_unicode()


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def align_up(n: int, a: int = GGUF_ALIGN) -> int:
    return (n + a - 1) // a * a


def f32_to_f16_bits(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", val))[0]


def make_f32_tensor(n_elems: int, fn) -> bytes:
    return struct.pack(f"<{n_elems}f", *(fn(i) for i in range(n_elems)))


def make_f16_tensor(n_elems: int, fn) -> bytes:
    return struct.pack(f"<{n_elems}H", *(f32_to_f16_bits(fn(i)) for i in range(n_elems)))


def build_synth_gguf(
    path: str,
    arch: str = "qwen3",
    dim: int = 34,
    n_heads: int = 2,
    n_kv_heads: int = 1,
    head_dim: int = 32,
    inter: int = 64,
    key_len_kv=None,
    val_len_kv=None,
    extra_kvs=None,
    matrix_type: int = GGML_TYPE_F32,
    output_override=None,
    q_proj_type=None,
):
    """Writes a minimal valid 1-layer Qwen2/Qwen3 GGUF with 256 byte-level tokens."""
    vocab = 256
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    if q_proj_type is None:
        q_proj_type = matrix_type

    kvs = [
        ("general.architecture", GGUF_TYPE_STRING, pack_str(arch)),
        ("tokenizer.ggml.model", GGUF_TYPE_STRING, pack_str("gpt2")),
        ("tokenizer.ggml.pre", GGUF_TYPE_STRING, pack_str("qwen2")),
        (f"{arch}.block_count", GGUF_TYPE_UINT32, struct.pack("<I", 1)),
        (f"{arch}.context_length", GGUF_TYPE_UINT32, struct.pack("<I", 64)),
        (f"{arch}.embedding_length", GGUF_TYPE_UINT32, struct.pack("<I", dim)),
        (f"{arch}.feed_forward_length", GGUF_TYPE_UINT32, struct.pack("<I", inter)),
        (f"{arch}.attention.head_count", GGUF_TYPE_UINT32, struct.pack("<I", n_heads)),
        (f"{arch}.attention.head_count_kv", GGUF_TYPE_UINT32, struct.pack("<I", n_kv_heads)),
        (f"{arch}.rope.freq_base", GGUF_TYPE_FLOAT32, struct.pack("<f", 1000000.0)),
        (f"{arch}.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, struct.pack("<f", 1e-6)),
    ]
    if key_len_kv is not None:
        kvs.append((f"{arch}.attention.key_length", key_len_kv[0], key_len_kv[1]))
    if val_len_kv is not None:
        kvs.append((f"{arch}.attention.value_length", val_len_kv[0], val_len_kv[1]))
    if extra_kvs:
        kvs.extend(extra_kvs)

    tok_payload = bytearray(struct.pack("<IQ", GGUF_TYPE_STRING, vocab))
    for b in range(vocab):
        tok_payload.extend(pack_str(BYTE_TO_UNI[b]))
    kvs.append(("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, bytes(tok_payload)))
    kvs.append(("tokenizer.ggml.merges", GGUF_TYPE_ARRAY, struct.pack("<IQ", GGUF_TYPE_STRING, 0)))

    def mat_bytes(rows: int, cols: int, ttype: int, seed: int) -> bytes:
        n = rows * cols
        if ttype == GGML_TYPE_F32:
            return make_f32_tensor(n, lambda i: (((i + seed) % 13) - 6) * 0.02)
        if ttype == GGML_TYPE_F16:
            return make_f16_tensor(n, lambda i: (((i + seed) % 13) - 6) * 0.02)
        if ttype == GGML_TYPE_Q8_0:
            blocks = (n + 31) // 32
            return bytes(blocks * 34)
        raise ValueError(f"unsupported matrix type {ttype}")

    def vec_f32(n: int, val: float = 1.0) -> bytes:
        return struct.pack(f"<{n}f", *([val] * n))

    tensors = [
        ("token_embd.weight", (dim, vocab), matrix_type, mat_bytes(vocab, dim, matrix_type, 1)),
        ("output_norm.weight", (dim,), GGML_TYPE_F32, vec_f32(dim, 1.0)),
        ("blk.0.attn_norm.weight", (dim,), GGML_TYPE_F32, vec_f32(dim, 1.0)),
        ("blk.0.attn_q.weight", (dim, q_dim), q_proj_type, mat_bytes(q_dim, dim, q_proj_type, 2)),
        ("blk.0.attn_k.weight", (dim, kv_dim), matrix_type, mat_bytes(kv_dim, dim, matrix_type, 3)),
        ("blk.0.attn_v.weight", (dim, kv_dim), matrix_type, mat_bytes(kv_dim, dim, matrix_type, 4)),
        ("blk.0.attn_output.weight", (q_dim, dim), matrix_type, mat_bytes(dim, q_dim, matrix_type, 5)),
        ("blk.0.ffn_norm.weight", (dim,), GGML_TYPE_F32, vec_f32(dim, 1.0)),
        ("blk.0.ffn_gate.weight", (dim, inter), matrix_type, mat_bytes(inter, dim, matrix_type, 6)),
        ("blk.0.ffn_up.weight", (dim, inter), matrix_type, mat_bytes(inter, dim, matrix_type, 7)),
        ("blk.0.ffn_down.weight", (inter, dim), matrix_type, mat_bytes(dim, inter, matrix_type, 8)),
    ]
    if arch == "qwen3":
        tensors.append(("blk.0.attn_q_norm.weight", (head_dim,), GGML_TYPE_F32, vec_f32(head_dim, 1.0)))
        tensors.append(("blk.0.attn_k_norm.weight", (head_dim,), GGML_TYPE_F32, vec_f32(head_dim, 1.0)))

    if output_override is not None:
        tensors.append(("output.weight", (dim, vocab), GGML_TYPE_F32, output_override))
    else:
        tensors.append(("output.weight", (dim, vocab), matrix_type, mat_bytes(vocab, dim, matrix_type, 9)))

    buf = bytearray()
    buf.extend(struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensors), len(kvs)))
    for k, vt, payload in kvs:
        buf.extend(pack_str(k))
        buf.extend(struct.pack("<I", vt))
        buf.extend(payload)

    rel_off = 0
    tensor_blobs = []
    for name, dims, ttype, raw in tensors:
        buf.extend(pack_str(name))
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", ttype, rel_off))
        tensor_blobs.append((rel_off, raw))
        rel_off = align_up(rel_off + len(raw))

    pad = align_up(len(buf)) - len(buf)
    buf.extend(b"\x00" * pad)
    data_start = len(buf)
    for roff, raw in tensor_blobs:
        cur = len(buf) - data_start
        if roff > cur:
            buf.extend(b"\x00" * (roff - cur))
        buf.extend(raw)

    with open(path, "wb") as f:
        f.write(buf)


def run_cli(cli: str, args):
    return subprocess.run([cli] + args, capture_output=True, text=True, errors="replace")


def parse_kv(text: str):
    out = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def test_non_aligned_float_cli_paths(cli: str, tmp: str):
    print("[1/3] Non-32-aligned F32 & F16 Qwen3 CLI/pool regression (P1-A / P2-1)...")
    for label, mtype in [("f32", GGML_TYPE_F32), ("f16", GGML_TYPE_F16)]:
        mpath = os.path.join(tmp, f"qwen3_dim34_{label}.gguf")
        build_synth_gguf(
            mpath,
            arch="qwen3",
            dim=34,
            n_heads=2,
            n_kv_heads=1,
            head_dim=32,
            inter=64,
            key_len_kv=(GGUF_TYPE_UINT32, struct.pack("<I", 32)),
            val_len_kv=(GGUF_TYPE_UINT32, struct.pack("<I", 32)),
            matrix_type=mtype,
        )
        r = run_cli(cli, ["inspect", mpath])
        assert r.returncode == 0, f"{label} inspect failed: {r.returncode} {r.stderr}"

        modes = [
            ["--ref"],
            ["-t", "1"],
            ["-t", "4", "--batch-size", "2"],
        ["-t", "4", "--batch-size", "5"],
        ["-t", "4", "--batch-size", "13"],
            ["-t", "4", "--batch-size", "0"],
            ["-t", "4", "--no-batch-prefill"],
            ["-t", "4", "--stream"],
        ]
        ref_gen_ids = None
        ref_top_id = None
        for flags in modes:
            rb = run_cli(cli, ["bench", mpath, "--prompt", "Hello world!", "--gen-tokens", "3"] + flags)
            assert rb.returncode == 0, f"{label} bench {flags} failed: {rb.returncode} {rb.stderr}"
            kv = parse_kv(rb.stdout)
            if ref_gen_ids is None:
                ref_gen_ids = kv["gen_ids"]
                ref_top_id = kv["step0_top_id"]
            else:
                assert kv["gen_ids"] == ref_gen_ids, f"{label} {flags} gen_ids {kv['gen_ids']} != {ref_gen_ids}"
                assert kv["step0_top_id"] == ref_top_id, f"{label} {flags} top_id {kv['step0_top_id']} != {ref_top_id}"

            rg = run_cli(cli, ["generate", mpath, "--prompt", "Hello world!", "--max-tokens", "3", "--dump-ids"] + flags)
            assert rg.returncode == 0, f"{label} generate {flags} failed: {rg.returncode} {rg.stderr}"
            gkv = parse_kv(rg.stderr)
            assert gkv["GEN_IDS"] == ref_gen_ids, f"{label} generate {flags} GEN_IDS {gkv['GEN_IDS']} != {ref_gen_ids}"

    bad_q8 = os.path.join(tmp, "qwen3_dim34_bad_q8.gguf")
    build_synth_gguf(
        bad_q8,
        arch="qwen3",
        dim=34,
        n_heads=2,
        n_kv_heads=1,
        head_dim=32,
        inter=64,
        key_len_kv=(GGUF_TYPE_UINT32, struct.pack("<I", 32)),
        val_len_kv=(GGUF_TYPE_UINT32, struct.pack("<I", 32)),
        matrix_type=GGML_TYPE_F32,
        q_proj_type=GGML_TYPE_Q8_0,
    )
    rq = run_cli(cli, ["inspect", bad_q8])
    assert rq.returncode == 2, f"non-aligned Q8_0 should fail with rc=2, got {rq.returncode}"


def test_wrong_type_metadata_fail_closed(cli: str, tmp: str):
    print("[2/3] Wrong-type length & alignment metadata fail-closed CLI regression (P1-B)...")
    bad_cases = [
        ("q3_vl_i32_0", "qwen3", 32, (GGUF_TYPE_UINT32, struct.pack("<I", 32)), (GGUF_TYPE_INT32, struct.pack("<i", 0)), None),
        ("q3_vl_i32_30", "qwen3", 32, (GGUF_TYPE_UINT32, struct.pack("<I", 32)), (GGUF_TYPE_INT32, struct.pack("<i", 30)), None),
        ("q3_vl_i32_32", "qwen3", 32, (GGUF_TYPE_UINT32, struct.pack("<I", 32)), (GGUF_TYPE_INT32, struct.pack("<i", 32)), None),
        ("q3_kl_i32_32", "qwen3", 32, (GGUF_TYPE_INT32, struct.pack("<i", 32)), None, None),
        ("q3_vl_u64_32", "qwen3", 32, (GGUF_TYPE_UINT32, struct.pack("<I", 32)), (GGUF_TYPE_UINT64, struct.pack("<Q", 32)), None),
        ("q2_vl_i32_0", "qwen2", 64, None, (GGUF_TYPE_INT32, struct.pack("<i", 0)), None),
        ("q2_vl_i32_30", "qwen2", 64, None, (GGUF_TYPE_INT32, struct.pack("<i", 30)), None),
        ("q2_kl_i32_32", "qwen2", 64, (GGUF_TYPE_INT32, struct.pack("<i", 32)), None, None),
        ("q2_vl_str", "qwen2", 64, None, (GGUF_TYPE_STRING, pack_str("32")), None),
        ("q3_align_i32", "qwen3", 32, (GGUF_TYPE_UINT32, struct.pack("<I", 32)), None, [("general.alignment", GGUF_TYPE_INT32, struct.pack("<i", 32))]),
    ]
    for name, arch, dim, kl, vl, extra in bad_cases:
        mpath = os.path.join(tmp, f"{name}.gguf")
        build_synth_gguf(mpath, arch=arch, dim=dim, n_heads=2, n_kv_heads=1, head_dim=32, inter=64, key_len_kv=kl, val_len_kv=vl, extra_kvs=extra)
        for subcmd in [
            ["inspect", mpath],
            ["generate", mpath, "--prompt", "Hi", "--max-tokens", "1", "-t", "1"],
            ["bench", mpath, "--prompt", "Hi", "--gen-tokens", "1", "-t", "1"],
        ]:
            r = run_cli(cli, subcmd)
            assert r.returncode == 2, f"{name} {subcmd[0]} expected rc=2, got {r.returncode}: {r.stdout} {r.stderr}"

    for name, arch, dim, kl in [
        ("q3_key_only_ok", "qwen3", 32, (GGUF_TYPE_UINT32, struct.pack("<I", 32))),
        ("q2_omitted_ok", "qwen2", 64, None),
    ]:
        mpath = os.path.join(tmp, f"{name}.gguf")
        build_synth_gguf(mpath, arch=arch, dim=dim, n_heads=2, n_kv_heads=1, head_dim=32, inter=64, key_len_kv=kl, val_len_kv=None)
        for subcmd in [
            ["inspect", mpath],
            ["generate", mpath, "--prompt", "Hi", "--max-tokens", "1", "-t", "1"],
            ["bench", mpath, "--prompt", "Hi", "--gen-tokens", "1", "-t", "1"],
        ]:
            r = run_cli(cli, subcmd)
            assert r.returncode == 0, f"{name} {subcmd[0]} expected rc=0, got {r.returncode}: {r.stderr}"


def test_non_finite_and_tie_logits(cli: str, tmp: str):
    print("[3/3] Non-finite logits fail-closed & deterministic tie-break CLI regression (P1-C)...")
    dim = 32
    vocab = 256
    for tag, bad_row, bad_val in [
        ("nan_r0", 0, float("nan")),
        ("nan_r255", 255, float("nan")),
        ("posinf_r128", 128, float("inf")),
        ("neginf_r128", 128, float("-inf")),
    ]:
        vals = [0.01] * (vocab * dim)
        vals[bad_row * dim] = bad_val
        out_raw = struct.pack(f"<{vocab * dim}f", *vals)
        mpath = os.path.join(tmp, f"{tag}.gguf")
        build_synth_gguf(
            mpath,
            arch="qwen3",
            dim=dim,
            n_heads=2,
            n_kv_heads=1,
            head_dim=32,
            inter=64,
            key_len_kv=(GGUF_TYPE_UINT32, struct.pack("<I", 32)),
            val_len_kv=(GGUF_TYPE_UINT32, struct.pack("<I", 32)),
            output_override=out_raw,
        )
        for cmd in [
            ["generate", mpath, "--prompt", "Hi", "--max-tokens", "1", "--ref"],
            ["generate", mpath, "--prompt", "Hi", "--max-tokens", "1", "-t", "1"],
            ["generate", mpath, "--prompt", "Hi", "--max-tokens", "1", "-t", "4"],
            ["generate", mpath, "--prompt", "Hi", "--max-tokens", "1", "-t", "4", "--dump-logits"],
            ["generate", mpath, "--prompt", "Hi", "--max-tokens", "1", "-t", "4", "--stream"],
            ["bench", mpath, "--prompt", "Hi", "--gen-tokens", "1", "--ref"],
            ["bench", mpath, "--prompt", "Hi", "--gen-tokens", "1", "-t", "4"],
            ["bench", mpath, "--prompt", "Hi", "--gen-tokens", "1", "-t", "4", "--stream"],
        ]:
            r = run_cli(cli, cmd)
            assert r.returncode == 2, f"{tag} {cmd} expected rc=2, got {r.returncode}"
            assert "non-finite" in r.stderr.lower(), f"{tag} {cmd} missing non-finite diagnostic: {r.stderr}"

    zero_raw = struct.pack(f"<{vocab * dim}f", *([0.0] * (vocab * dim)))
    tie_path = os.path.join(tmp, "tie_zero.gguf")
    build_synth_gguf(
        tie_path,
        arch="qwen3",
        dim=dim,
        n_heads=2,
        n_kv_heads=1,
        head_dim=32,
        inter=64,
        key_len_kv=(GGUF_TYPE_UINT32, struct.pack("<I", 32)),
        val_len_kv=(GGUF_TYPE_UINT32, struct.pack("<I", 32)),
        extra_kvs=[("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, struct.pack("<I", 255))],
        output_override=zero_raw,
    )
    for flags in [["--ref"], ["-t", "1"], ["-t", "4"], ["-t", "4", "--dump-logits"], ["-t", "4", "--stream"]]:
        r = run_cli(cli, ["generate", tie_path, "--prompt", "Hi", "--max-tokens", "2", "--dump-ids"] + flags)
        assert r.returncode == 0, f"tie {flags} failed: {r.stderr}"
        kv = parse_kv(r.stderr)
        assert kv["GEN_IDS"] == "0,0", f"tie {flags} expected GEN_IDS=0,0, got {kv}"




def make_q4_k_tensor(n_rows: int, n_cols: int, seed: int) -> bytes:
    assert n_cols % 256 == 0
    n_blocks = (n_rows * n_cols) // 256
    out = bytearray()
    for b in range(n_blocks):
        blk = bytearray(144)
        blk[0] = 0x00
        blk[1] = 0x34  # d = 0.25
        blk[2] = 0x00
        blk[3] = 0x30  # dmin = 0.125
        for j in range(12):
            blk[4 + j] = ((b * 13 + j * 7 + seed) % 63) & 0xFF
        for j in range(128):
            lo = (b + j + seed) & 0x0F
            hi = ((b * 3 + j + seed) & 0x0F) << 4
            blk[16 + j] = lo | hi
        out.extend(blk)
    return bytes(out)


def make_q6_k_tensor(n_rows: int, n_cols: int, seed: int) -> bytes:
    assert n_cols % 256 == 0
    n_blocks = (n_rows * n_cols) // 256
    out = bytearray()
    for b in range(n_blocks):
        blk = bytearray(210)
        for j in range(128):
            blk[j] = ((b * 11 + j * 5 + seed) & 0xFF)
        for j in range(64):
            blk[128 + j] = ((b * 7 + j * 3 + seed) & 0xFF)
        for j in range(16):
            blk[192 + j] = (((b + j + seed) % 9) - 4) & 0xFF
        blk[208] = 0x00
        blk[209] = 0x30  # d = 0.125
        out.extend(blk)
    return bytes(out)


def build_synth_qwen3moe_gguf(
    path: str,
    dim: int = 32,
    n_heads: int = 2,
    n_kv_heads: int = 1,
    head_dim: int = 32,
    expert_count: int = 4,
    expert_used_count: int = 2,
    expert_ffn: int = 64,
    matrix_type: int = GGML_TYPE_F32,
    expert_type=None,
    ec_kv=None,
    euc_kv=None,
    effn_kv=None,
    router_override=None,
):
    """Writes a minimal valid 1-layer Qwen3-MoE GGUF with 3D stacked expert tensors."""
    vocab = 256
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    if expert_type is None:
        expert_type = matrix_type

    kvs = [
        ("general.architecture", GGUF_TYPE_STRING, pack_str("qwen3moe")),
        ("tokenizer.ggml.model", GGUF_TYPE_STRING, pack_str("gpt2")),
        ("tokenizer.ggml.pre", GGUF_TYPE_STRING, pack_str("qwen2")),
        ("qwen3moe.block_count", GGUF_TYPE_UINT32, struct.pack("<I", 1)),
        ("qwen3moe.context_length", GGUF_TYPE_UINT32, struct.pack("<I", 64)),
        ("qwen3moe.embedding_length", GGUF_TYPE_UINT32, struct.pack("<I", dim)),
        ("qwen3moe.feed_forward_length", GGUF_TYPE_UINT32, struct.pack("<I", expert_ffn * max(1, expert_used_count))),
        ("qwen3moe.attention.head_count", GGUF_TYPE_UINT32, struct.pack("<I", n_heads)),
        ("qwen3moe.attention.head_count_kv", GGUF_TYPE_UINT32, struct.pack("<I", n_kv_heads)),
        ("qwen3moe.attention.key_length", GGUF_TYPE_UINT32, struct.pack("<I", head_dim)),
        ("qwen3moe.attention.value_length", GGUF_TYPE_UINT32, struct.pack("<I", head_dim)),
        ("qwen3moe.rope.freq_base", GGUF_TYPE_FLOAT32, struct.pack("<f", 1000000.0)),
        ("qwen3moe.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, struct.pack("<f", 1e-6)),
        ("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, struct.pack("<I", 255)),
    ]
    kvs.append(("qwen3moe.expert_count", ec_kv[0], ec_kv[1]) if ec_kv else ("qwen3moe.expert_count", GGUF_TYPE_UINT32, struct.pack("<I", expert_count)))
    kvs.append(("qwen3moe.expert_used_count", euc_kv[0], euc_kv[1]) if euc_kv else ("qwen3moe.expert_used_count", GGUF_TYPE_UINT32, struct.pack("<I", expert_used_count)))
    kvs.append(("qwen3moe.expert_feed_forward_length", effn_kv[0], effn_kv[1]) if effn_kv else ("qwen3moe.expert_feed_forward_length", GGUF_TYPE_UINT32, struct.pack("<I", expert_ffn)))

    tok_payload = bytearray(struct.pack("<IQ", GGUF_TYPE_STRING, vocab))
    for b in range(vocab):
        tok_payload.extend(pack_str(BYTE_TO_UNI[b]))
    kvs.append(("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, bytes(tok_payload)))
    kvs.append(("tokenizer.ggml.merges", GGUF_TYPE_ARRAY, struct.pack("<IQ", GGUF_TYPE_STRING, 0)))

    def mat_bytes(rows: int, cols: int, ttype: int, seed: int) -> bytes:
        n = rows * cols
        if ttype == GGML_TYPE_F32:
            return make_f32_tensor(n, lambda i: (((i + seed) % 13) - 6) * 0.02)
        if ttype == GGML_TYPE_F16:
            return make_f16_tensor(n, lambda i: (((i + seed) % 13) - 6) * 0.02)
        if ttype == GGML_TYPE_Q4_K:
            return make_q4_k_tensor(rows, cols, seed)
        if ttype == GGML_TYPE_Q6_K:
            return make_q6_k_tensor(rows, cols, seed)
        raise ValueError(f"unsupported type {ttype}")

    def vec_f32(n: int, val: float = 1.0) -> bytes:
        return struct.pack(f"<{n}f", *([val] * n))

    ec_actual = max(1, expert_count)
    effn_actual = max(1, expert_ffn)
    router_raw = router_override if router_override is not None else mat_bytes(ec_actual, dim, GGML_TYPE_F32, 11)
    gate_exps_raw = b"".join(mat_bytes(effn_actual, dim, expert_type, 20 + e * 3) for e in range(ec_actual))
    up_exps_raw = b"".join(mat_bytes(effn_actual, dim, expert_type, 21 + e * 3) for e in range(ec_actual))
    down_exps_raw = b"".join(mat_bytes(dim, effn_actual, expert_type, 22 + e * 3) for e in range(ec_actual))

    tensors = [
        ("token_embd.weight", (dim, vocab), matrix_type, mat_bytes(vocab, dim, matrix_type, 1)),
        ("output_norm.weight", (dim,), GGML_TYPE_F32, vec_f32(dim, 1.0)),
        ("output.weight", (dim, vocab), matrix_type, mat_bytes(vocab, dim, matrix_type, 9)),
        ("blk.0.attn_norm.weight", (dim,), GGML_TYPE_F32, vec_f32(dim, 1.0)),
        ("blk.0.attn_q.weight", (dim, q_dim), matrix_type, mat_bytes(q_dim, dim, matrix_type, 2)),
        ("blk.0.attn_k.weight", (dim, kv_dim), matrix_type, mat_bytes(kv_dim, dim, matrix_type, 3)),
        ("blk.0.attn_v.weight", (dim, kv_dim), matrix_type, mat_bytes(kv_dim, dim, matrix_type, 4)),
        ("blk.0.attn_q_norm.weight", (head_dim,), GGML_TYPE_F32, vec_f32(head_dim, 1.0)),
        ("blk.0.attn_k_norm.weight", (head_dim,), GGML_TYPE_F32, vec_f32(head_dim, 1.0)),
        ("blk.0.attn_output.weight", (q_dim, dim), matrix_type, mat_bytes(dim, q_dim, matrix_type, 5)),
        ("blk.0.ffn_norm.weight", (dim,), GGML_TYPE_F32, vec_f32(dim, 1.0)),
        ("blk.0.ffn_gate_inp.weight", (dim, ec_actual), GGML_TYPE_F32, router_raw),
        ("blk.0.ffn_gate_exps.weight", (dim, effn_actual, ec_actual), expert_type, gate_exps_raw),
        ("blk.0.ffn_up_exps.weight", (dim, effn_actual, ec_actual), expert_type, up_exps_raw),
        ("blk.0.ffn_down_exps.weight", (effn_actual, dim, ec_actual), expert_type, down_exps_raw),
    ]

    buf = bytearray()
    buf.extend(struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensors), len(kvs)))
    for k, vt, payload in kvs:
        buf.extend(pack_str(k))
        buf.extend(struct.pack("<I", vt))
        buf.extend(payload)

    rel_off = 0
    tensor_blobs = []
    for name, dims, ttype, raw in tensors:
        buf.extend(pack_str(name))
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", ttype, rel_off))
        tensor_blobs.append((rel_off, raw))
        rel_off = align_up(rel_off + len(raw))

    pad = align_up(len(buf)) - len(buf)
    buf.extend(b"\x00" * pad)
    data_start = len(buf)
    for roff, raw in tensor_blobs:
        cur = len(buf) - data_start
        if roff > cur:
            buf.extend(b"\x00" * (roff - cur))
        buf.extend(raw)

    with open(path, "wb") as f:
        f.write(buf)


def py_qwen3moe_single_token_logits(dim, n_heads, n_kv_heads, head_dim, ec, top_k, effn, tok_id):
    """Independent Python reference of exact Qwen3-MoE 1-layer math for cross-checking."""
    vocab = 256
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    eps = 1e-6

    def gen_mat(rows, cols, seed):
        return [[(((r * cols + c + seed) % 13) - 6) * 0.02 for c in range(cols)] for r in range(rows)]

    def mv(mat, x):
        return [sum(w * xv for w, xv in zip(row, x)) for row in mat]

    def rmsnorm(x):
        inv = 1.0 / math.sqrt(sum(v * v for v in x) / len(x) + eps)
        return [v * inv for v in x]

    def rmsnorm_heads(v, nh, hd):
        out = []
        for h in range(nh):
            out.extend(rmsnorm(v[h * hd:(h + 1) * hd]))
        return out

    embd = gen_mat(vocab, dim, 1)
    x = list(embd[tok_id])

    # Attention (pos=0 -> RoPE is exact identity, single-token causal attention output == v_head)
    xb = rmsnorm(x)
    q = rmsnorm_heads(mv(gen_mat(q_dim, dim, 2), xb), n_heads, head_dim)
    k = rmsnorm_heads(mv(gen_mat(kv_dim, dim, 3), xb), n_kv_heads, head_dim)
    v = mv(gen_mat(kv_dim, dim, 4), xb)
    att_out = []
    group = n_heads // n_kv_heads
    for h in range(n_heads):
        kvh = h // group
        att_out.extend(v[kvh * head_dim:(kvh + 1) * head_dim])
    o_proj = mv(gen_mat(dim, q_dim, 5), att_out)
    x = [a + b for a, b in zip(x, o_proj)]

    # MoE FFN
    xb = rmsnorm(x)
    r_logits = mv(gen_mat(ec, dim, 11), xb)
    rmax = max(r_logits)
    exps = [math.exp(v - rmax) for v in r_logits]
    esum = sum(exps)
    probs = [v / esum for v in exps]
    # Top-k with lowest-index tie-breaking
    order = sorted(range(ec), key=lambda e: (-probs[e], e))[:top_k]
    wsum = sum(probs[e] for e in order)
    weights = [probs[e] / wsum for e in order]

    moe_acc = [0.0] * dim
    for e, w in zip(order, weights):
        gate = mv(gen_mat(effn, dim, 20 + e * 3), xb)
        up = mv(gen_mat(effn, dim, 21 + e * 3), xb)
        act = [(g / (1.0 + math.exp(-g))) * u for g, u in zip(gate, up)]
        down = mv(gen_mat(dim, effn, 22 + e * 3), act)
        moe_acc = [a + w * d for a, d in zip(moe_acc, down)]
    x = [a + b for a, b in zip(x, moe_acc)]

    xb = rmsnorm(x)
    return mv(gen_mat(vocab, dim, 9), xb)


def test_v3_qwen3moe_cli_e2e_and_fail_closed(cli: str, tmp: str):
    print("[4/4] v0.3 Qwen3-MoE E2E (--ref / -t 4 / batch / --no-batch-prefill / --stream / Q4_K / fail-closed)...")

    # 1. F32 synthetic Qwen3-MoE: verify inspect, independent Python reference logits, and parity across all modes
    f32_path = os.path.join(tmp, "qwen3moe_f32.gguf")
    build_synth_qwen3moe_gguf(
        f32_path, dim=32, n_heads=2, n_kv_heads=1, head_dim=32,
        expert_count=4, expert_used_count=2, expert_ffn=64, matrix_type=GGML_TYPE_F32,
    )
    ri = run_cli(cli, ["inspect", f32_path])
    assert ri.returncode == 0, f"qwen3moe inspect failed: {ri.stderr}"
    ikv = parse_kv(ri.stdout)
    assert ikv["arch"] == "qwen3moe", f"expected arch=qwen3moe, got {ikv}"
    assert ikv["expert_count"] == "4", f"expected expert_count=4, got {ikv}"
    assert ikv["expert_used_count"] == "2", f"expected expert_used_count=2, got {ikv}"
    assert ikv["expert_feed_forward_length"] == "64", f"expected expert_feed_forward_length=64, got {ikv}"

    # Independent Python ground-truth check on single token 'A' (id 65)
    py_logits = py_qwen3moe_single_token_logits(32, 2, 1, 32, 4, 2, 64, ord("A"))
    py_top = max(range(len(py_logits)), key=lambda i: (py_logits[i], -i))
    rg_py = run_cli(cli, ["generate", f32_path, "--prompt", "A", "--max-tokens", "1", "--ref", "--dump-logits"])
    assert rg_py.returncode == 0, f"qwen3moe ref single-tok failed: {rg_py.stderr}"
    first8_line = [l for l in rg_py.stderr.splitlines() if l.startswith("STEP0_FIRST8=")][0]
    got_first8 = [float(x) for x in first8_line.split("=", 1)[1].split(",")]
    for k in range(8):
        assert abs(got_first8[k] - py_logits[k]) < 1e-4, f"Py ref logit[{k}] {got_first8[k]} != {py_logits[k]}"
    top_line = [l for l in rg_py.stderr.splitlines() if l.startswith("STEP0_TOP_ID=")][0]
    got_top = int(top_line.split()[0].split("=")[1])
    assert got_top == py_top, f"Py ref top_id {got_top} != {py_top}"

    modes = [
        ["--ref"],
        ["-t", "1"],
        ["-t", "4", "--batch-size", "2"],
        ["-t", "4", "--no-batch-prefill"],
        ["-t", "4", "--stream"],
        ["-t", "4", "--stream", "--no-batch-prefill"],
    ]
    ref_gen_ids = None
    ref_top_id = None
    for flags in modes:
        rb = run_cli(cli, ["bench", f32_path, "--prompt", "Hello MoE!", "--gen-tokens", "3"] + flags)
        assert rb.returncode == 0, f"qwen3moe f32 bench {flags} failed: {rb.stderr}"
        kv = parse_kv(rb.stdout)
        if ref_gen_ids is None:
            ref_gen_ids = kv["gen_ids"]
            ref_top_id = kv["step0_top_id"]
        else:
            assert kv["gen_ids"] == ref_gen_ids, f"qwen3moe f32 {flags} gen_ids {kv['gen_ids']} != {ref_gen_ids}"
            assert kv["step0_top_id"] == ref_top_id, f"qwen3moe f32 {flags} top_id {kv['step0_top_id']} != {ref_top_id}"

        rg = run_cli(cli, ["generate", f32_path, "--prompt", "Hello MoE!", "--max-tokens", "3", "--dump-ids"] + flags)
        assert rg.returncode == 0, f"qwen3moe f32 generate {flags} failed: {rg.stderr}"
        gkv = parse_kv(rg.stderr)
        assert gkv["GEN_IDS"] == ref_gen_ids, f"qwen3moe f32 generate {flags} GEN_IDS {gkv['GEN_IDS']} != {ref_gen_ids}"

    # 2. Q4_K / Q6_K synthetic Qwen3-MoE (dim=256, expert_ffn=256): verify bit-exact parity across pool modes & --stream
    q4k_path = os.path.join(tmp, "qwen3moe_q4k.gguf")
    build_synth_qwen3moe_gguf(
        q4k_path, dim=256, n_heads=2, n_kv_heads=1, head_dim=128,
        expert_count=4, expert_used_count=2, expert_ffn=256,
        matrix_type=GGML_TYPE_Q6_K, expert_type=GGML_TYPE_Q4_K,
    )
    ri4 = run_cli(cli, ["inspect", q4k_path])
    assert ri4.returncode == 0, f"qwen3moe q4k inspect failed: {ri4.stderr}"
    pool_ref_ids = None
    pool_ref_bits = None
    for flags in [
        ["-t", "1"],
        ["-t", "4", "--batch-size", "2"],
        ["-t", "4", "--no-batch-prefill"],
        ["-t", "4", "--stream"],
        ["-t", "4", "--stream", "--no-batch-prefill"],
    ]:
        rg = run_cli(cli, ["generate", q4k_path, "--prompt", "Hi MoE world!", "--max-tokens", "3", "--dump-logits"] + flags)
        assert rg.returncode == 0, f"qwen3moe q4k generate {flags} failed: {rg.stderr}"
        gkv = parse_kv(rg.stderr)
        top_bits = [tok for tok in rg.stderr.split() if tok.startswith("STEP0_TOP_BITS=")][0]
        if pool_ref_ids is None:
            pool_ref_ids = gkv["GEN_IDS"]
            pool_ref_bits = top_bits
        else:
            assert gkv["GEN_IDS"] == pool_ref_ids, f"qwen3moe q4k {flags} GEN_IDS mismatch"
            assert top_bits == pool_ref_bits, f"qwen3moe q4k {flags} {top_bits} != {pool_ref_bits}"
    # Also verify --ref numerical tolerance vs fast path on Q4_K/Q6_K MoE:
    # --ref uses f32 activations while fast path quantizes activations to Q8_0 (matching llama.cpp/ggml),
    # so we assert bounded step-0 logit agreement rather than universal bit-exactness against --ref.
    r_q4_ref = run_cli(cli, ["generate", q4k_path, "--prompt", "Hi MoE world!", "--max-tokens", "2", "--ref", "--dump-logits"])
    assert r_q4_ref.returncode == 0, f"qwen3moe q4k --ref failed: {r_q4_ref.stderr}"
    ref_top_line = [l for l in r_q4_ref.stderr.splitlines() if l.startswith("STEP0_TOP_ID=")][0]
    ref_top_parts = dict(tok.split("=", 1) for tok in ref_top_line.split())
    r_q4_fast0 = run_cli(cli, ["generate", q4k_path, "--prompt", "Hi MoE world!", "--max-tokens", "2", "-t", "1", "--dump-logits"])
    assert r_q4_fast0.returncode == 0
    fast_top_line = [l for l in r_q4_fast0.stderr.splitlines() if l.startswith("STEP0_TOP_ID=")][0]
    fast_top_parts = dict(tok.split("=", 1) for tok in fast_top_line.split())
    assert ref_top_parts["STEP0_TOP_ID"] == fast_top_parts["STEP0_TOP_ID"], (
        f"qwen3moe q4k step0 top_id drift: ref={ref_top_parts} fast={fast_top_parts}"
    )
    ref_v = float(ref_top_parts["STEP0_TOP_VAL"])
    fast_v = float(fast_top_parts["STEP0_TOP_VAL"])
    assert abs(fast_v - ref_v) <= max(1.0, 0.01 * abs(ref_v)), (
        f"qwen3moe q4k step0 logit drift exceeds 1%: fast={fast_v} ref={ref_v}"
    )

    # Adversarial counterexample regression (P1-B): dim=256 Q6_K/Q4_K MoE on "Hello" (4 tokens).
    # Fast modes (1T / 4T / --stream / --no-batch-prefill) MUST stay bit-exact across all modes,
    # while --ref (f32 activations) agrees on step-0 top token and logit within 1% Q8_0 activation tolerance
    # even though token 4 can flip on near-tied logits under activation quantization.
    ce_ref_ids = None
    ce_ref_bits = None
    ce_fast_val = None
    ce_fast_id = None
    for flags in [
        ["-t", "1"],
        ["-t", "4"],
        ["-t", "4", "--stream"],
        ["-t", "4", "--no-batch-prefill"],
    ]:
        r_ce = run_cli(cli, ["generate", q4k_path, "--prompt", "Hello", "--max-tokens", "4", "--dump-logits"] + flags)
        assert r_ce.returncode == 0, f"qwen3moe counterexample {flags} failed: {r_ce.stderr}"
        ce_kv = parse_kv(r_ce.stderr)
        ce_top_line = [l for l in r_ce.stderr.splitlines() if l.startswith("STEP0_TOP_ID=")][0]
        ce_top_parts = dict(tok.split("=", 1) for tok in ce_top_line.split())
        if ce_ref_ids is None:
            ce_ref_ids = ce_kv["GEN_IDS"]
            ce_ref_bits = ce_top_parts["STEP0_TOP_BITS"]
            ce_fast_id = ce_top_parts["STEP0_TOP_ID"]
            ce_fast_val = float(ce_top_parts["STEP0_TOP_VAL"])
        else:
            assert ce_kv["GEN_IDS"] == ce_ref_ids, f"counterexample {flags} GEN_IDS diverged across fast modes"
            assert ce_top_parts["STEP0_TOP_BITS"] == ce_ref_bits, f"counterexample {flags} STEP0_TOP_BITS diverged"
    r_ce_ref = run_cli(cli, ["generate", q4k_path, "--prompt", "Hello", "--max-tokens", "4", "--ref", "--dump-logits"])
    assert r_ce_ref.returncode == 0, f"qwen3moe counterexample --ref failed: {r_ce_ref.stderr}"
    ce_ref_top_line = [l for l in r_ce_ref.stderr.splitlines() if l.startswith("STEP0_TOP_ID=")][0]
    ce_ref_top_parts = dict(tok.split("=", 1) for tok in ce_ref_top_line.split())
    assert ce_ref_top_parts["STEP0_TOP_ID"] == ce_fast_id
    ce_ref_v = float(ce_ref_top_parts["STEP0_TOP_VAL"])
    assert abs(ce_fast_val - ce_ref_v) <= max(1.0, 0.01 * abs(ce_ref_v)), (
        f"counterexample step0 logit drift exceeds 1%: fast={ce_fast_val} ref={ce_ref_v}"
    )

    # 3. Wrong-type & invalid-bound Qwen3-MoE metadata MUST fail closed (rc=2)
    bad_moe_cases = [
        ("moe_ec_i32", dict(ec_kv=(GGUF_TYPE_INT32, struct.pack("<i", 4)))),
        ("moe_euc_u64", dict(euc_kv=(GGUF_TYPE_UINT64, struct.pack("<Q", 2)))),
        ("moe_effn_str", dict(effn_kv=(GGUF_TYPE_STRING, pack_str("64")))),
        ("moe_euc_zero", dict(expert_used_count=0)),
        ("moe_euc_gt_ec", dict(expert_count=4, expert_used_count=5)),
        ("moe_ec_zero", dict(expert_count=0, expert_used_count=0)),
        ("moe_effn_zero", dict(expert_ffn=0)),
    ]
    for name, kwargs in bad_moe_cases:
        mpath = os.path.join(tmp, f"{name}.gguf")
        build_synth_qwen3moe_gguf(mpath, **kwargs)
        for subcmd in [
            ["inspect", mpath],
            ["generate", mpath, "--prompt", "Hi", "--max-tokens", "1", "-t", "1"],
            ["bench", mpath, "--prompt", "Hi", "--gen-tokens", "1", "-t", "1"],
        ]:
            r = run_cli(cli, subcmd)
            assert r.returncode == 2, f"{name} {subcmd[0]} expected rc=2, got {r.returncode}: {r.stdout} {r.stderr}"

    # 4. Non-finite router weights MUST fail closed (rc=2) across all execution modes
    bad_router_vals = [0.01] * (4 * 32)
    bad_router_vals[2 * 32] = float("nan")
    nan_router_path = os.path.join(tmp, "qwen3moe_nan_router.gguf")
    build_synth_qwen3moe_gguf(
        nan_router_path,
        router_override=struct.pack(f"<{4 * 32}f", *bad_router_vals),
    )
    for cmd in [
        ["generate", nan_router_path, "--prompt", "Hello!", "--max-tokens", "1", "--ref"],
        ["generate", nan_router_path, "--prompt", "Hello!", "--max-tokens", "1", "-t", "1"],
        ["generate", nan_router_path, "--prompt", "Hello!", "--max-tokens", "1", "-t", "4", "--batch-size", "2"],
        ["generate", nan_router_path, "--prompt", "Hello!", "--max-tokens", "1", "-t", "4", "--stream"],
        ["bench", nan_router_path, "--prompt", "Hello!", "--gen-tokens", "1", "-t", "4"],
    ]:
        r = run_cli(cli, cmd)
        assert r.returncode == 2, f"nan router {cmd} expected rc=2, got {r.returncode}"



def test_v3_sampler_and_live_streaming_cli(cli: str, tmp: str):
    print("[5/5] v0.3 Proved Sampler (--temp/--top-k/--top-p/--repeat-penalty/--seed) & --live streaming CLI...")
    # Build a synthetic Qwen3-MoE F32 model with uniform zero output weights (near-tied logits -> seed divergence!)
    moe_path = os.path.join(tmp, "qwen3moe_sample.gguf")
    build_synth_qwen3moe_gguf(moe_path, dim=32, expert_ffn=32, expert_count=4, expert_used_count=2, matrix_type=GGML_TYPE_F32)

    # 1. --live mode: clean stdout matches default generate; stderr has compact [rattle-llm] summary
    r_def = run_cli(cli, ["generate", moe_path, "--prompt", "Hi", "--max-tokens", "4", "-t", "2", "--dump-ids"])
    r_live = run_cli(cli, ["generate", moe_path, "--prompt", "Hi", "--max-tokens", "4", "-t", "2", "--live", "--dump-ids"])
    assert r_def.returncode == 0 and r_live.returncode == 0, f"live failed: {r_live.stderr}"
    assert r_def.stdout == r_live.stdout, f"--live stdout diverged: {r_live.stdout!r} vs {r_def.stdout!r}"
    assert parse_kv(r_def.stderr)["GEN_IDS"] == parse_kv(r_live.stderr)["GEN_IDS"]
    assert "[rattle-llm] prompt_tokens=" in r_live.stderr and "tok_s=" in r_live.stderr, f"missing --live summary: {r_live.stderr}"
    assert "[rattle-llm]" not in r_def.stderr, "default generate must not print --live summary"

    # 2. Seeded sampling determinism across repeated runs, --ref vs -t 4, and --stream on Qwen3-MoE
    samp_flags = ["--temp", "0.8", "--top-k", "40", "--top-p", "0.9", "--repeat-penalty", "1.15", "--repeat-last-n", "32", "--seed", "12345", "--live", "--dump-ids"]
    r_s1 = run_cli(cli, ["generate", moe_path, "--prompt", "Hi MoE", "--max-tokens", "6", "-t", "4"] + samp_flags)
    r_s2 = run_cli(cli, ["generate", moe_path, "--prompt", "Hi MoE", "--max-tokens", "6", "-t", "4"] + samp_flags)
    r_s_stream = run_cli(cli, ["generate", moe_path, "--prompt", "Hi MoE", "--max-tokens", "6", "-t", "4", "--stream"] + samp_flags)
    r_s_ref = run_cli(cli, ["generate", moe_path, "--prompt", "Hi MoE", "--max-tokens", "6", "--ref"] + samp_flags)
    for tag, r in [("s1", r_s1), ("s2", r_s2), ("stream", r_s_stream), ("ref", r_s_ref)]:
        assert r.returncode == 0, f"moe sample {tag} failed: {r.stderr}"
    ids_s1 = parse_kv(r_s1.stderr)["GEN_IDS"]
    assert parse_kv(r_s2.stderr)["GEN_IDS"] == ids_s1, "same seed must be deterministic"
    assert parse_kv(r_s_stream.stderr)["GEN_IDS"] == ids_s1, "--stream + sampling mismatch"
    assert parse_kv(r_s_ref.stderr)["GEN_IDS"] == ids_s1, "--ref + sampling mismatch"

    # 3. Different seed diverges when temp > 0
    r_other = run_cli(cli, [
        "generate", moe_path, "--prompt", "Hi MoE", "--max-tokens", "6", "-t", "4",
        "--temp", "0.8", "--top-k", "40", "--top-p", "0.9", "--repeat-penalty", "1.15", "--repeat-last-n", "32",
        "--seed", "99999", "--dump-ids",
    ])
    assert r_other.returncode == 0, f"other seed failed: {r_other.stderr}"
    assert parse_kv(r_other.stderr)["GEN_IDS"] != ids_s1, "different seed should diverge on temp=0.8"

    # 4. Invalid sampling CLI flags MUST fail closed (rc=2)
    bad_arg_cases = [
        ["--temp", "-1"],
        ["--temp", "nan"],
        ["--temp", "inf"],
        ["--temp"],
        ["--top-p", "0"],
        ["--top-p", "-0.2"],
        ["--top-p", "1.5"],
        ["--top-p", "nan"],
        ["--repeat-penalty", "0"],
        ["--repeat-penalty", "-1"],
        ["--repeat-penalty", "nan"],
        ["--seed", "-1"],
        ["--top-k", "-5"],
    ]
    for bad in bad_arg_cases:
        r = run_cli(cli, ["generate", moe_path, "--prompt", "Hi", "--max-tokens", "1"] + bad)
        assert r.returncode == 2, f"invalid sampling args {bad} expected rc=2, got {r.returncode}: {r.stderr}"

    # 5. Non-finite logits under sampling MUST still fail closed (rc=2)
    nan_path = os.path.join(tmp, "qwen3_nan_sample.gguf")
    build_synth_gguf(nan_path, arch="qwen3", dim=32, inter=32, n_heads=2, n_kv_heads=2, head_dim=16, matrix_type=GGML_TYPE_F32, output_override=struct.pack(f"<{256 * 32}f", *[float("nan")] * (256 * 32)))
    for flags in [
        ["--ref", "--temp", "0.7", "--top-k", "10", "--top-p", "0.9", "--repeat-penalty", "1.2", "--seed", "42"],
        ["-t", "4", "--temp", "0.7", "--top-k", "10", "--top-p", "0.9", "--repeat-penalty", "1.2", "--seed", "42", "--live"],
        ["-t", "4", "--stream", "--temp", "0.7", "--top-k", "10", "--top-p", "0.9", "--seed", "42"],
    ]:
        r = run_cli(cli, ["generate", nan_path, "--prompt", "Hi", "--max-tokens", "1"] + flags)
        assert r.returncode == 2, f"nan logits + sampling {flags} expected rc=2, got {r.returncode}"

    # 6. P2-A regression: --dump-logits STEP0_TOP_* must always report true argmax even under stochastic sampling
    for base_flags in [["--ref"], ["-t", "2"]]:
        r_g = run_cli(cli, ["generate", moe_path, "--prompt", "Hi", "--max-tokens", "1", "--live", "--dump-logits"] + base_flags)
        r_s = run_cli(cli, ["generate", moe_path, "--prompt", "Hi", "--max-tokens", "1", "--live", "--dump-logits", "--temp", "0.8", "--seed", "42"] + base_flags)
        assert r_g.returncode == 0 and r_s.returncode == 0, f"dump-logits sampling failed: {r_g.stderr} / {r_s.stderr}"
        g_top = [l for l in r_g.stderr.splitlines() if l.startswith("STEP0_TOP_ID=")][0]
        s_top = [l for l in r_s.stderr.splitlines() if l.startswith("STEP0_TOP_ID=")][0]
        assert g_top == s_top, f"STEP0_TOP_* changed under sampling ({base_flags}): greedy={g_top!r} vs sampled={s_top!r}"
        # P2-B regression on generate --max-tokens 1 --live: zero decode steps -> decode_steps=0, tok_s=0.000
        assert "decode_steps=0" in r_g.stderr and "tok_s=0.000" in r_g.stderr, (
            f"generate --max-tokens 1 --live must report decode_steps=0 tok_s=0.000, got: {r_g.stderr}"
        )

    # 7. P2-B regression: bench --gen-tokens 1 executes 0 decode forwards and must not fabricate throughput
    for base_flags in [["--ref"], ["-t", "2"]]:
        rb1 = run_cli(cli, ["bench", moe_path, "--prompt", "Hi", "--gen-tokens", "1"] + base_flags)
        assert rb1.returncode == 0, f"bench --gen-tokens 1 {base_flags} failed: {rb1.stderr}"
        bkv = parse_kv(rb1.stdout)
        assert bkv["gen_tokens"] == "1", f"expected gen_tokens=1, got {bkv}"
        assert bkv["decode_steps"] == "0", f"expected decode_steps=0 for gen_tokens=1, got {bkv}"
        assert bkv["gen_ms"] == "0.000", f"expected gen_ms=0.000 for gen_tokens=1, got {bkv}"
        assert bkv["gen_tok_s"] == "0.000", f"expected gen_tok_s=0.000 for gen_tokens=1, got {bkv}"



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True, help="Path to rattle_llm_cli binary")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        test_non_aligned_float_cli_paths(args.cli, tmp)
        test_wrong_type_metadata_fail_closed(args.cli, tmp)
        test_non_finite_and_tie_logits(args.cli, tmp)
        test_v3_qwen3moe_cli_e2e_and_fail_closed(args.cli, tmp)
        test_v3_sampler_and_live_streaming_cli(args.cli, tmp)
    print("ALL CLI INTEGRATION REGRESSION TESTS PASSED!")


if __name__ == "__main__":
    main()

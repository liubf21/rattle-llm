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
    return subprocess.run([cli] + args, capture_output=True, text=True)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True, help="Path to rattle_llm_cli binary")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        test_non_aligned_float_cli_paths(args.cli, tmp)
        test_wrong_type_metadata_fail_closed(args.cli, tmp)
        test_non_finite_and_tie_logits(args.cli, tmp)
    print("ALL CLI INTEGRATION REGRESSION TESTS PASSED!")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Real-model GGUF inspection, Qwen2 BPE tokenizer parity, and 320 MiB RLIMIT_AS adversarial tests."""

import argparse
import os
import resource
import struct
import subprocess
import sys
import tempfile
import unicodedata


def read_u32(f):
    return struct.unpack("<I", f.read(4))[0]


def read_i32(f):
    return struct.unpack("<i", f.read(4))[0]


def read_u64(f):
    return struct.unpack("<Q", f.read(8))[0]


def read_str(f):
    n = read_u64(f)
    return f.read(n).decode("utf-8", errors="replace")


def skip_or_read(f, vt, keep=False):
    if vt in (0, 1, 7):
        return f.read(1)[0]
    if vt in (2, 3):
        return struct.unpack("<H", f.read(2))[0]
    if vt == 4:
        return read_u32(f)
    if vt == 5:
        return read_i32(f)
    if vt == 6:
        return struct.unpack("<f", f.read(4))[0]
    if vt == 8:
        return read_str(f)
    if vt in (10, 11, 12):
        return read_u64(f)
    if vt == 9:
        et = read_u32(f)
        cnt = read_u64(f)
        if keep:
            return [skip_or_read(f, et, keep=True) for _ in range(cnt)]
        for _ in range(cnt):
            skip_or_read(f, et, keep=False)
        return cnt
    raise ValueError(f"Unknown GGUF value type {vt}")


def load_reference_gguf(path):
    tokens = token_types = merges = None
    tensors = {}
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF"
        ver = read_u32(f)
        assert ver == 3
        n_tensors = read_u64(f)
        n_kv = read_u64(f)
        for _ in range(n_kv):
            k = read_str(f)
            vt = read_u32(f)
            if k in ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges"):
                v = skip_or_read(f, vt, keep=True)
                if k == "tokenizer.ggml.tokens":
                    tokens = v
                elif k == "tokenizer.ggml.token_type":
                    token_types = v
                else:
                    merges = v
            else:
                skip_or_read(f, vt, keep=False)
        for _ in range(n_tensors):
            name = read_str(f)
            nd = read_u32(f)
            dims = [read_u64(f) for _ in range(nd)]
            tt = read_u32(f)
            off = read_u64(f)
            tensors[name] = (dims, tt, off)
        meta_end = f.tell()
        data_start = ((meta_end + 31) // 32) * 32

        # Reference output_norm.weight (F32)
        norm_dims, _, norm_off = tensors["output_norm.weight"]
        dim = norm_dims[0]
        f.seek(data_start + norm_off)
        norm_w = struct.unpack(f"<{dim}f", f.read(dim * 4))

        # Reference token_embd.weight row 0 (Q8_0)
        _, _, embd_off = tensors["token_embd.weight"]
        f.seek(data_start + embd_off)
        n_blocks = dim // 32
        deq0 = []
        total = struct.unpack("<f", struct.pack("<f", 0.0))[0]
        for b in range(n_blocks):
            blk = f.read(34)
            scale = struct.unpack("<f", struct.pack("<f", struct.unpack("<e", blk[:2])[0]))[0]
            qs = struct.unpack("<32b", blk[2:])
            bsum = 0.0
            for j in range(32):
                qf = struct.unpack("<f", struct.pack("<f", float(qs[j])))[0]
                deq0.append(struct.unpack("<f", struct.pack("<f", scale * qf))[0])
                prod = struct.unpack("<f", struct.pack("<f", qf * norm_w[b * 32 + j]))[0]
                bsum = struct.unpack("<f", struct.pack("<f", bsum + prod))[0]
            sprod = struct.unpack("<f", struct.pack("<f", scale * bsum))[0]
            total = struct.unpack("<f", struct.pack("<f", total + sprod))[0]

    return tokens, token_types, merges, norm_w, deq0, total


def build_ref_bpe(tokens, token_types, merges):
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    tok2id = {t: i for i, t in enumerate(tokens)}
    bpe_ranks = {}
    for rank, rule in enumerate(merges):
        a, b = rule.split(" ")
        bpe_ranks[(a, b)] = rank
    specials = [(tokens[i], i) for i, tt in enumerate(token_types) if tt in (3, 4)]
    specials.sort(key=lambda x: -len(x[0]))
    return b2u, tok2id, bpe_ranks, specials


def is_letter(ch):
    return unicodedata.category(ch).startswith("L")


def is_digit(ch):
    return ch.isascii() and ch.isdigit()


def is_ws(ch):
    return ch.isspace()


def ref_pretokenize_qwen2(text):
    chunks = []
    i = 0
    n = len(text)
    while i < n:
        # 1. Contractions
        if text[i] == "'":
            low3 = text[i : i + 3].lower()
            low2 = text[i : i + 2].lower()
            if low3 in ("'re", "'ve", "'ll"):
                chunks.append(text[i : i + 3])
                i += 3
                continue
            if low2 in ("'s", "'t", "'m", "'d"):
                chunks.append(text[i : i + 2])
                i += 2
                continue
        ch = text[i]
        # 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if is_letter(ch):
            j = i + 1
            while j < n and is_letter(text[j]):
                j += 1
            chunks.append(text[i:j])
            i = j
            continue
        if ch not in ("\r", "\n") and not is_digit(ch) and i + 1 < n and is_letter(text[i + 1]):
            j = i + 2
            while j < n and is_letter(text[j]):
                j += 1
            chunks.append(text[i:j])
            i = j
            continue
        # 3. \p{N}
        if is_digit(ch):
            chunks.append(ch)
            i += 1
            continue
        # 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        punct_start = None
        if ch == " " and i + 1 < n and not is_ws(text[i + 1]) and not is_letter(text[i + 1]) and not is_digit(text[i + 1]):
            punct_start = i + 2
        elif not is_ws(ch):
            punct_start = i + 1
        if punct_start is not None:
            j = punct_start
            while j < n and not is_ws(text[j]) and not is_letter(text[j]) and not is_digit(text[j]):
                j += 1
            while j < n and text[j] in ("\r", "\n"):
                j += 1
            chunks.append(text[i:j])
            i = j
            continue
        # 5, 6, 7. Whitespace
        j = i
        last_nl = None
        while j < n and is_ws(text[j]):
            if text[j] in ("\r", "\n"):
                last_nl = j + 1
            j += 1
        if last_nl is not None:
            chunks.append(text[i:last_nl])
            i = last_nl
        elif j == n:
            chunks.append(text[i:j])
            i = j
        elif j - i > 1:
            chunks.append(text[i : j - 1])
            i = j - 1
        else:
            chunks.append(text[i : i + 1])
            i += 1
    return chunks


def ref_encode_qwen2(text, b2u, tok2id, bpe_ranks, specials):
    out = []
    pos = 0
    seg_start = 0
    while pos < len(text):
        matched = None
        for sp_str, sp_id in specials:
            if text.startswith(sp_str, pos):
                matched = (sp_str, sp_id)
                break
        if matched is not None:
            if seg_start < pos:
                out.extend(_ref_encode_plain(text[seg_start:pos], b2u, tok2id, bpe_ranks))
            out.append(matched[1])
            pos += len(matched[0])
            seg_start = pos
        else:
            pos += 1
    if seg_start < len(text):
        out.extend(_ref_encode_plain(text[seg_start:], b2u, tok2id, bpe_ranks))
    return out


def _ref_encode_plain(plain, b2u, tok2id, bpe_ranks):
    ids = []
    for chunk in ref_pretokenize_qwen2(plain):
        word = [b2u[b] for b in chunk.encode("utf-8")]
        while len(word) >= 2:
            best_rank = None
            best_idx = -1
            for k in range(len(word) - 1):
                r = bpe_ranks.get((word[k], word[k + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_idx = k
            if best_rank is None:
                break
            word[best_idx : best_idx + 2] = [word[best_idx] + word[best_idx + 1]]
        for p in word:
            ids.append(tok2id[p])
    return ids


def f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", v))[0]


def make_adversarial_payloads(tmpdir):
    def u32(v):
        return struct.pack("<I", v)

    def u64(v):
        return struct.pack("<Q", v)

    def gstr(b):
        return u64(len(b)) + b

    cases = {}
    # 1. Truncated header
    cases["truncated_header.gguf"] = b"GGUF\x03\x00"
    # 2. Huge tensor_count (10^9)
    cases["huge_tensor_count.gguf"] = b"GGUF" + u32(3) + u64(10**9) + u64(0)
    # 3. Huge kv_count (10^9)
    cases["huge_kv_count.gguf"] = b"GGUF" + u32(3) + u64(0) + u64(10**9)
    # 4. Huge string length (100 GiB)
    cases["huge_string_len.gguf"] = b"GGUF" + u32(3) + u64(0) + u64(1) + u64(100 * 1024**3)
    # 5. Overflowing tensor dimensions (2^40 * 2^40)
    cases["overflow_dims.gguf"] = (
        b"GGUF" + u32(3) + u64(1) + u64(0) + gstr(b"bad.w") + u32(2) + u64(1 << 40) + u64(1 << 40) + u32(0) + u64(0)
    )
    # 6. OOB tensor offset
    oob = b"GGUF" + u32(3) + u64(1) + u64(0) + gstr(b"oob.w") + u32(1) + u64(32) + u32(8) + u64(1024 * 1024)
    oob += b"\x00" * ((32 - len(oob) % 32) % 32 + 64)
    cases["oob_tensor_offset.gguf"] = oob

    paths = []
    for name, payload in cases.items():
        p = os.path.join(tmpdir, name)
        with open(p, "wb") as f:
            f.write(payload)
        paths.append((name, p))
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--model", required=True)
    args = ap.parse_args()

    print("=== 1. Real Qwen2.5-0.5B-Instruct GGUF Inspection & Quant Bit-Exact Check ===")
    tokens, token_types, merges, norm_w, deq0, ref_dot = load_reference_gguf(args.model)
    res = subprocess.run([args.probe, "inspect", args.model], capture_output=True, text=True, check=True)
    print(res.stdout.strip())

    # Verify exact IEEE-754 f32 bits of output_norm, token_embd[0] dequant, and Q8_0 dot product!
    expected_norm0 = f32_bits(norm_w[0])
    expected_norm1 = f32_bits(norm_w[1])
    expected_norm_last = f32_bits(norm_w[-1])
    expected_embd0_0 = f32_bits(deq0[0])
    expected_embd0_31 = f32_bits(deq0[31])
    expected_dot = f32_bits(ref_dot)
    assert f"NORM0_BITS={expected_norm0} NORM1_BITS={expected_norm1} NORM_LAST_BITS={expected_norm_last}" in res.stdout, (
        f"NORM mismatch: expected {expected_norm0}, {expected_norm1}, {expected_norm_last}"
    )
    assert f"EMBD0_0_BITS={expected_embd0_0} EMBD0_31_BITS={expected_embd0_31} DOT_EMBD0_NORM_BITS={expected_dot}" in res.stdout, (
        f"Q8_0 mismatch: expected {expected_embd0_0}, {expected_embd0_31}, {expected_dot}"
    )
    assert "GGUF v3 tensors=291 kv=26 align=32 data_offset=5947744 file_len=675710816" in res.stdout
    assert "META blocks=24 ctx=32768 dim=896 ffn=4864 heads=14 kv_heads=2" in res.stdout
    assert "TOKENIZER vocab_size=151936 bos=151643 eos=151645" in res.stdout
    print("PASS: Real GGUF header, metadata, all 291 tensors, F32 reader, and Q8_0 dot product match bit-for-bit!")

    print("\n=== 2. Real Qwen2.5 Tokenizer Parity (English, Chinese, Code, ChatML) ===")
    b2u, tok2id, bpe_ranks, specials = build_ref_bpe(tokens, token_types, merges)
    prompts = [
        ("english", "Hello, world! Qwen2.5-0.5B isn't just fast; it's verified in 2026."),
        ("chinese", "你好，世界！基于形式化验证的 Qwen2.5 推理引擎正在运行。"),
        ("code", "fn dot_q8_0(a: &[u8], x: &[f32]) -> f32 {\n    let mut sum = 0.0;\n    sum + 42.0\n}\n"),
        (
            "chatml",
            "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\nExplain 2+2=4 in one sentence.<|im_end|>\n"
            "<|im_start|>assistant\n",
        ),
    ]
    for label, text in prompts:
        ref_ids = ref_encode_qwen2(text, b2u, tok2id, bpe_ranks, specials)
        r = subprocess.run([args.probe, "tokenize", args.model, "-"], input=text.encode("utf-8"), capture_output=True, check=True)
        got_str = r.stdout.decode("utf-8").strip()
        got_ids = [int(x) for x in got_str.split(",")] if got_str else []
        assert got_ids == ref_ids, f"MISMATCH on {label}:\n  got={got_ids}\n  ref={ref_ids}"
        print(f"  PASS [{label:8s}]: {len(got_ids):3d} tokens EXACT MATCH (first 8: {got_ids[:8]})")

    print("\n=== 3. Adversarial Malformed GGUF Tests under 320 MiB RLIMIT_AS ===")
    limit_bytes = 320 * 1024 * 1024

    def set_rlimit():
        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))

    with tempfile.TemporaryDirectory() as td:
        for name, path in make_adversarial_payloads(td):
            r = subprocess.run(
                [args.probe, "parse-strict", path],
                capture_output=True,
                text=True,
                preexec_fn=set_rlimit,
            )
            assert r.returncode == 1, f"{name}: expected clean exit 1, got rc={r.returncode} stdout={r.stdout!r} stderr={r.stderr!r}"
            assert "REJECTED:" in r.stdout, f"{name}: expected REJECTED output, got {r.stdout!r}"
            print(f"  PASS [{name:24s}]: rc={r.returncode} {r.stdout.strip()}")

    print("\nALL M1 REAL-MODEL, TOKENIZER PARITY, AND 320 MiB RLIMIT_AS TESTS PASSED!")


if __name__ == "__main__":
    main()

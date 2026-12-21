#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent NumPy reference Qwen2.5 forward pass cross-verifying rattle_llm_cli logits & greedy tokens."""

import argparse
import struct
import subprocess
import numpy as np


def read_u32(f):
    return struct.unpack("<I", f.read(4))[0]


def read_i32(f):
    return struct.unpack("<i", f.read(4))[0]


def read_u64(f):
    return struct.unpack("<Q", f.read(8))[0]


def read_str(f):
    n = read_u64(f)
    return f.read(n).decode("utf-8", errors="replace")


def read_val(f, vt):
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
        if et in (0, 1, 7):
            f.seek(cnt, 1)
        elif et in (2, 3):
            f.seek(cnt * 2, 1)
        elif et in (4, 5, 6):
            f.seek(cnt * 4, 1)
        elif et in (10, 11, 12):
            f.seek(cnt * 8, 1)
        else:
            for _ in range(cnt):
                read_val(f, et)
        return cnt
    raise ValueError(vt)


class RefQwen2:
    def __init__(self, path):
        self.meta = {}
        self.tensors = {}
        with open(path, "rb") as f:
            assert f.read(4) == b"GGUF"
            assert read_u32(f) == 3
            n_t = read_u64(f)
            n_kv = read_u64(f)
            for _ in range(n_kv):
                k = read_str(f)
                vt = read_u32(f)
                self.meta[k] = read_val(f, vt)
            for _ in range(n_t):
                name = read_str(f)
                nd = read_u32(f)
                dims = [read_u64(f) for _ in range(nd)]
                tt = read_u32(f)
                off = read_u64(f)
                self.tensors[name] = (dims, tt, off)
            meta_end = f.tell()
            self.data_start = ((meta_end + 31) // 32) * 32
        self.raw = np.memmap(path, dtype=np.uint8, mode="r")

        self.dim = self.meta["qwen2.embedding_length"]
        self.inter = self.meta["qwen2.feed_forward_length"]
        self.n_layers = self.meta["qwen2.block_count"]
        self.n_heads = self.meta["qwen2.attention.head_count"]
        self.n_kv_heads = self.meta["qwen2.attention.head_count_kv"]
        self.head_dim = self.dim // self.n_heads
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.rope_theta = float(self.meta["qwen2.rope.freq_base"])
        self.eps = float(self.meta["qwen2.attention.layer_norm_rms_epsilon"])
        self.vocab_size = int(self.meta["tokenizer.ggml.tokens"])
        self.eos_id = int(self.meta["tokenizer.ggml.eos_token_id"])
        self.bos_id = int(self.meta["tokenizer.ggml.bos_token_id"])

        # Pre-dequantize all weights into float32 numpy arrays for fast exact reference inference.
        self.w = {}
        for name in self.tensors:
            self.w[name] = self._load_tensor(name)

    def _load_tensor(self, name):
        dims, tt, off = self.tensors[name]
        abs_off = self.data_start + off
        nelems = 1
        for d in dims:
            nelems *= d
        if tt == 0:  # F32
            arr = self.raw[abs_off : abs_off + nelems * 4].view(np.float32).copy()
            return arr.reshape(tuple(reversed(dims)))
        if tt == 8:  # Q8_0
            n_blocks = nelems // 32
            raw_blk = self.raw[abs_off : abs_off + n_blocks * 34].reshape(n_blocks, 34)
            scales = raw_blk[:, :2].copy().view(np.float16).astype(np.float32).reshape(n_blocks, 1)
            qs = raw_blk[:, 2:].view(np.int8).astype(np.float32)
            arr = (scales * qs).reshape(tuple(reversed(dims)))
            return arr
        raise ValueError(f"Unsupported tensor type {tt} for {name}")

    def rmsnorm(self, x, w):
        return (x / np.sqrt(np.mean(x * x, dtype=np.float32) + np.float32(self.eps))) * w

    def rope_neox(self, v, n_heads, pos):
        v = v.reshape(n_heads, self.head_dim).copy()
        half = self.head_dim // 2
        i = np.arange(half, dtype=np.float64)
        inv_freq = 1.0 / (self.rope_theta ** ((2.0 * i) / float(self.head_dim)))
        angles = float(pos) * inv_freq
        cos = np.cos(angles).astype(np.float32)
        sin = np.sin(angles).astype(np.float32)
        x0 = v[:, :half].copy()
        x1 = v[:, half:].copy()
        v[:, :half] = x0 * cos - x1 * sin
        v[:, half:] = x0 * sin + x1 * cos
        return v.reshape(-1)

    def generate(self, prompt_ids, max_tokens):
        max_seq = len(prompt_ids) + max_tokens + 4
        k_cache = np.zeros((self.n_layers, max_seq, self.n_kv_heads, self.head_dim), dtype=np.float32)
        v_cache = np.zeros((self.n_layers, max_seq, self.n_kv_heads, self.head_dim), dtype=np.float32)
        group = self.n_heads // self.n_kv_heads
        inv_sqrt_hd = np.float32(1.0 / np.sqrt(float(self.head_dim)))

        def step_fn(tok, pos, need_logits):
            x = self.w["token_embd.weight"][tok].copy()
            for l in range(self.n_layers):
                xb = self.rmsnorm(x, self.w[f"blk.{l}.attn_norm.weight"])
                q = self.w[f"blk.{l}.attn_q.weight"] @ xb + self.w[f"blk.{l}.attn_q.bias"]
                k = self.w[f"blk.{l}.attn_k.weight"] @ xb + self.w[f"blk.{l}.attn_k.bias"]
                v = self.w[f"blk.{l}.attn_v.weight"] @ xb + self.w[f"blk.{l}.attn_v.bias"]
                q = self.rope_neox(q, self.n_heads, pos)
                k = self.rope_neox(k, self.n_kv_heads, pos)
                k_cache[l, pos] = k.reshape(self.n_kv_heads, self.head_dim)
                v_cache[l, pos] = v.reshape(self.n_kv_heads, self.head_dim)

                q_h = q.reshape(self.n_heads, self.head_dim)
                attn_out = np.zeros((self.n_heads, self.head_dim), dtype=np.float32)
                for h in range(self.n_heads):
                    kvh = h // group
                    scores = (k_cache[l, : pos + 1, kvh] @ q_h[h]) * inv_sqrt_hd
                    scores = scores - np.max(scores)
                    probs = np.exp(scores)
                    probs = probs / np.sum(probs)
                    attn_out[h] = probs @ v_cache[l, : pos + 1, kvh]
                x = x + self.w[f"blk.{l}.attn_output.weight"] @ attn_out.reshape(-1)

                xb = self.rmsnorm(x, self.w[f"blk.{l}.ffn_norm.weight"])
                gate = self.w[f"blk.{l}.ffn_gate.weight"] @ xb
                up = self.w[f"blk.{l}.ffn_up.weight"] @ xb
                hb = (gate / (np.float32(1.0) + np.exp(-gate))) * up
                x = x + self.w[f"blk.{l}.ffn_down.weight"] @ hb

            if not need_logits:
                return None
            xb = self.rmsnorm(x, self.w["output_norm.weight"])
            w_out = self.w["output.weight"] if "output.weight" in self.w else self.w["token_embd.weight"]
            return w_out @ xb

        for p in range(len(prompt_ids) - 1):
            step_fn(prompt_ids[p], p, False)

        pos = len(prompt_ids) - 1
        cur = prompt_ids[pos]
        step0_logits = None
        gen = []
        for s in range(max_tokens):
            logits = step_fn(cur, pos, True)
            if s == 0:
                step0_logits = logits
            nxt = int(np.argmax(logits))
            if nxt == self.eos_id or nxt == self.bos_id:
                break
            gen.append(nxt)
            cur = nxt
            pos += 1
        return step0_logits, gen


def parse_cli_output(stdout, stderr=""):
    res = {}
    res["output"] = stdout.strip()
    for line in (stdout + "\n" + stderr).splitlines():
        if line.startswith("PROMPT_IDS="):
            res["prompt_ids"] = [int(x) for x in line.split("=", 1)[1].split(",") if x]
        elif line.startswith("STEP0_TOP_ID="):
            parts = dict(kv.split("=") for kv in line.split())
            res["top_id"] = int(parts["STEP0_TOP_ID"])
            res["top_val"] = float(parts["STEP0_TOP_VAL"])
        elif line.startswith("STEP0_FIRST8="):
            res["first8"] = [float(x) for x in line.split("=", 1)[1].split(",")]
        elif line.startswith("GEN_IDS="):
            res["gen_ids"] = [int(x) for x in line.split("=", 1)[1].split(",") if x]
        elif line.startswith("OUTPUT="):
            res["output"] = line.split("=", 1)[1]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--model", required=True)
    args = ap.parse_args()

    print("Loading independent NumPy reference Qwen2.5 model...")
    ref = RefQwen2(args.model)

    cases = [
        ("english", "What is 2+2? Answer in one sentence.", 32),
        ("chinese", "用一句话介绍什么是形式化验证。", 48),
    ]
    for label, prompt, max_tok in cases:
        print(f"\n=== Cross-Verifying [{label}] ===")
        r = subprocess.run(
            [
                args.cli,
                "generate",
                "--model",
                args.model,
                "--chatml",
                "--ref", "--dump-logits",
                "--max-tokens",
                str(max_tok),
                "--prompt",
                prompt,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        got = parse_cli_output(r.stdout, r.stderr)
        ref_logits, ref_gen = ref.generate(got["prompt_ids"], max_tok)
        ref_top_id = int(np.argmax(ref_logits))
        ref_top_val = float(ref_logits[ref_top_id])
        ref_first8 = [float(ref_logits[j]) for j in range(8)]
        max_first8_diff = max(abs(a - b) for a, b in zip(got["first8"], ref_first8))
        top_val_diff = abs(got["top_val"] - ref_top_val)

        print(f"  rattle_llm_cli output : {got['output']}")
        print(f"  step0 top_id          : got={got['top_id']} ref={ref_top_id} (top_val_diff={top_val_diff:.2e}, first8_max_diff={max_first8_diff:.2e})")
        print(f"  gen_ids ({len(got['gen_ids'])} tokens)  : got={got['gen_ids']}")
        print(f"  ref_ids ({len(ref_gen)} tokens)  : ref={ref_gen}")

        assert got["top_id"] == ref_top_id, f"step0 top_id mismatch: {got['top_id']} vs {ref_top_id}"
        assert top_val_diff < 1e-3, f"top_val_diff too large: {top_val_diff}"
        assert max_first8_diff < 1e-3, f"first8_max_diff too large: {max_first8_diff}"
        assert got["gen_ids"] == ref_gen, f"gen_ids mismatch:\n  got={got['gen_ids']}\n  ref={ref_gen}"
        print(f"  PASS [{label}]: 100% EXACT GREEDY TOKEN MATCH & LOGIT PARITY!")

    print("\nALL M2 END-TO-END QWEN2.5-0.5B CROSS-VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()

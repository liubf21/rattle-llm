#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Benchmark real llama.cpp (via llama-cpp-python) on the exact same GGUF and prompt token IDs."""

import argparse
import ctypes
import os
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-ids", required=True)
    ap.add_argument("--gen-tokens", type=int, default=32)
    ap.add_argument("--threads", "-t", type=int, default=1)
    args = ap.parse_args()

    import llama_cpp
    import numpy as np

    prompt_ids = [int(x) for x in args.prompt_ids.split(",") if x.strip()]
    n_ctx = max(512, len(prompt_ids) + args.gen_tokens + 64)

    pkg_dir = os.path.dirname(llama_cpp.__file__)
    lib_bytes = 0
    for root, _, files in os.walk(pkg_dir):
        for fn in files:
            if fn.endswith(".so") or ".so." in fn:
                lib_bytes += os.path.getsize(os.path.join(root, fn))

    llm = llama_cpp.Llama(
        model_path=args.model,
        n_ctx=n_ctx,
        n_threads=args.threads,
        n_threads_batch=args.threads,
        n_batch=max(512, len(prompt_ids)),
        logits_all=False,
        verbose=False,
    )
    n_vocab = llm.n_vocab()

    def last_logits() -> np.ndarray:
        ptr = llama_cpp.llama_get_logits_ith(llm._ctx.ctx, -1)
        if not ptr:
            ptr = llama_cpp.llama_get_logits(llm._ctx.ctx)
        return np.ctypeslib.as_array(ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float)), shape=(n_vocab,))

    llm.reset()
    t0 = time.perf_counter()
    llm.eval(prompt_ids)
    t1 = time.perf_counter()

    logits0 = last_logits()
    next_tok = int(np.argmax(logits0))
    step0_id = next_tok
    step0_val = float(logits0[next_tok])

    gen_ids = [next_tok]
    decode_steps = 0
    t2 = time.perf_counter()
    for _ in range(max(args.gen_tokens - 1, 0)):
        llm.eval([next_tok])
        logits = last_logits()
        next_tok = int(np.argmax(logits))
        gen_ids.append(next_tok)
        decode_steps += 1
    t3 = time.perf_counter()

    prompt_s = max(t1 - t0, 1e-9)
    gen_s = max(t3 - t2, 1e-9) if decode_steps > 0 else 0.0
    gen_tok_s = (decode_steps / gen_s) if decode_steps > 0 else 0.0

    print("mode=llama_cpp")
    print(f"version={llama_cpp.__version__}")
    print(f"lib_bytes={lib_bytes}")
    print(f"threads={args.threads}")
    print(f"prompt_tokens={len(prompt_ids)}")
    print(f"gen_tokens={args.gen_tokens}")
    print(f"decode_steps={decode_steps}")
    print(f"prompt_ms={prompt_s * 1000.0:.3f}")
    print(f"prompt_tok_s={len(prompt_ids) / prompt_s:.3f}")
    print(f"gen_ms={gen_s * 1000.0:.3f}")
    print(f"gen_tok_s={gen_tok_s:.3f}")
    print(f"step0_top_id={step0_id}")
    print(f"step0_top_val={step0_val:.6f}")
    print("gen_ids=" + ",".join(str(x) for x in gen_ids))
    return 0


if __name__ == "__main__":
    sys.exit(main())

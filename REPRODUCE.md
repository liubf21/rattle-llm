# Reproducing Proofs, Tests, Security Checks, and Benchmarks

## Prerequisites

- **OS / CPU**: Linux `x86_64` with AVX2 + FMA (`x86-64-v3`).
- **Build & Verification Toolchain**:
  - Bazel `9.3.1` (pinned in `.bazelversion`)
  - Rattle `0.2.0` (`x86_64-linux`), configured via a local (gitignored) `.bazelrc.local`:
    ```text
    common --override_module=rattle=/path/to/rattle-0.2.0-linux-x86_64/rattle
    ```
- **Optional (for Real-Model Verification & Benchmarks)**:
  - `gcc` with OpenMP (`-fopenmp`) for `bench/c_qwen2_bench.c`
  - `python3` + `numpy` for `tests/verify_m1_real.py`, `tests/verify_m2_ref.py`, and `bench/validate_results.py`
  - `llama-cpp-python` (wrapping upstream `llama.cpp`) for strict 4-engine benchmark & Coder-3B cross-verification
  - Official GGUF models (stored **outside** this repository):
    - **Qwen2.5-0.5B-Instruct Q8_0**: `qwen2.5-0.5b-instruct-q8_0.gguf` (`675,710,816` bytes, SHA-256 `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e`)
      - Download: `https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf`
    - **Qwen3-1.7B Q4_K_M**: `Qwen3-1.7B-Q4_K_M.gguf` (`1,107,409,472` bytes, SHA-256 `b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897`)
      - Download: `https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf`
    - **Qwen2.5-Coder-3B-Instruct Q4_K_M**: `qwen2.5-coder-3b-instruct-q4_k_m.gguf` (`2,104,932,800` bytes, SHA-256 `724fb256bec1ff062b2f65e4569e871ad2e95ab2a3989723d1769c54294730b7`)
      - Download: `https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF/resolve/main/qwen2.5-coder-3b-instruct-q4_k_m.gguf`
    - **Qwen3-30B-A3B Q4_K_M (MoE)**: `Qwen3-30B-A3B-Q4_K_M.gguf` (`18,556,685,824` bytes, SHA-256 `0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5`)
      - Download: `https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf`
    - **Qwen4-35B-A3B Q4_K_M (`qwen4exp`, 3-shard)**: `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` .. `00003-of-00003.gguf` (`32,897,838,496` bytes total across 3 shards, `882` tensors, `gguf_version=3`; cross-verified against mainline `llama.cpp` `llama-completion --no-conversation --temp 0 --top-k 1` built with `-DGGML_NATIVE=ON`)

---

## 1. Verify Spec Integrity & Zero-Escape Audit (No Rattle Needed)

```bash
# Frozen v0.1/v0.2/v0.3 specs and v0.4 spec extension SHA-256 must match exactly:
printf '%s  specs/LlmSpec.antt\n' 019b34d0ee7e42fa38b15b0f7d0910079c6bf89ad6a7c366adadf91febaf3290 | sha256sum -c -
printf '%s  specs/V2Spec.antt\n' 7f8fa1c1b95275cb7dd66e38944c664cfeb9df155b331d1c8861873853653448 | sha256sum -c -
printf '%s  specs/V3Spec.antt\n' f1c05eeb04ff2c7cb72fe91c9ed04319ab7338921d7b0af4634b087cafeccc5a | sha256sum -c -
printf '%s  specs/V4Spec.antt\n' f386d90f251a4c7dc04643f582b3c092c5b2b29366e9983d5c1ee11944cebed2 | sha256sum -c -

# Zero proof escapes / unsafe / #[partial] / proved = False / unproved / axioms across code & BUILD files:
python3 - << 'PY'
import os, re, sys
pat = re.compile(r'\b(unsafe|assume|admit|sorry|axioms?|unproved|trust_me|unchecked)\b|#\[partial\]|\bproved\s*=\s*False\b')
roots = ["src", "kernels", "specs", "proofs", "smoke", "tests", "BUILD.bazel", "MODULE.bazel"]
hits = []
def strip_comment(path, line):
    if path.endswith(".rt"): return line.split("//", 1)[0]
    if path.endswith(".antt"): return line.split("--", 1)[0]
    return line.split("#", 1)[0]
for r in roots:
    paths = [r] if os.path.isfile(r) else [os.path.join(dp, fn) for dp, _, fns in os.walk(r) for fn in sorted(fns)]
    for p in paths:
        if p.endswith(".py"): continue
        for i, line in enumerate(open(p, encoding="utf-8"), 1):
            if pat.search(strip_comment(p, line)):
                hits.append(f"{p}:{i}: {line.rstrip()}")
assert not hits, "\n".join(hits)
print("Zero-escape audit passed.")
PY

# Fail-closed benchmark validator & deterministic strict 4-engine regression suite (9 positive/negative tests):
bash bench/test_gate.sh
```

---

## 2. Build, Machine-Prove All AnTT Theorems & Run All Unit/Conformance Tests

```bash
bazel build //...
# Runs default portable x86-64-v3 test targets (4 targets; manual AVX-512 targets are invoked explicitly in §7):
bazel test //... --nocache_test_results --test_output=all

# Verify zero unproved or axiom artifacts in bazel-bin/:
test -z "$(find bazel-bin/ -name '*.unproved' -o -name '*.axioms')"

# Verify static-PIE binary footprint (v0.4: 1,420,312 B x86-64-v3 / 1,416,944 B AVX-512, NEEDED=0):
ls -lh bazel-bin/rattle_llm_cli bazel-bin/rattle_llm_cli_avx512
file bazel-bin/rattle_llm_cli bazel-bin/rattle_llm_cli_avx512
readelf -d bazel-bin/rattle_llm_cli | grep NEEDED || echo 'NEEDED=0'
```

---

## 3. Adversarial GGUF Bomb Rejection Under 320 MiB `RLIMIT_AS`

```bash
BOMB_FILE="$(mktemp)"
python3 - "$BOMB_FILE" << 'PY'
import struct, sys
# GGUF v3 header claiming 10^12 tensors and 10^12 KV entries in a 24-byte file
with open(sys.argv[1], "wb") as f:
    f.write(struct.pack("<IIQQ", 0x46554747, 3, 10**12, 10**12))
PY

set +e
(ulimit -v $((320 * 1024)); ./bazel-bin/rattle_llm_cli inspect "$BOMB_FILE")
RC=$?
set -e
rm -f "$BOMB_FILE"
test "$RC" -eq 2
echo "GGUF bomb cleanly rejected with exit code $RC under 320 MiB RLIMIT_AS"
```

---

## 4. Real Qwen2.5-0.5B-Instruct (Q8_0) Verification & 4-Engine Benchmark

Set `Q8_MODEL=/path/to/qwen2.5-0.5b-instruct-q8_0.gguf`:

```bash
# Inspect model structure, budgets & Qwen2/GPT-2 metadata compatibility:
./bazel-bin/rattle_llm_cli inspect "$Q8_MODEL"

# Generate English & Chinese responses:
./bazel-bin/rattle_llm_cli generate "$Q8_MODEL" \
  --prompt "What is 2+2? Answer in one sentence." --chat --max-tokens 32 --threads 16
./bazel-bin/rattle_llm_cli generate "$Q8_MODEL" \
  --prompt "用一句话介绍什么是形式化验证。" --chat --max-tokens 48 --threads 16

# M1 GGUF/tokenizer + adversarial 320 MiB RLIMIT_AS Python verification:
python3 tests/verify_m1_real.py --probe ./bazel-bin/tests/m1_probe --model "$Q8_MODEL"

# M2 independent NumPy reference forward-pass cross-verification (EN + ZH logits & greedy tokens):
python3 tests/verify_m2_ref.py --cli ./bazel-bin/rattle_llm_cli --model "$Q8_MODEL"

# Strict 4-engine benchmark (default fail-closed if llama_cpp is unavailable):
bash bench/run.sh "$Q8_MODEL"

# Optional non-release 3-engine subset when llama-cpp-python is not installed:
bash bench/run.sh --allow-missing-llama-cpp "$Q8_MODEL"
```

---

## 5. Real Qwen3-1.7B (`Q4_K_M`, QK-Norm) Multi-Mode Parity & Benchmarks

Set `QWEN3_MODEL=/path/to/Qwen3-1.7B-Q4_K_M.gguf`:

```bash
# Inspect Qwen3 metadata (head_dim, q_dim, QK-Norm tensors) using header-only pread64:
./bazel-bin/rattle_llm_cli inspect "$QWEN3_MODEL"

# Compare batched prefill (16T), single-token prefill (--no-batch-prefill), streaming (--stream),
# and scalar reference (--ref):
PROMPT="What is 2+2? Answer in one sentence."
./bazel-bin/rattle_llm_cli bench "$QWEN3_MODEL" --prompt "$PROMPT" --chat --no-think --gen-tokens 32 -t 16
./bazel-bin/rattle_llm_cli bench "$QWEN3_MODEL" --prompt "$PROMPT" --chat --no-think --gen-tokens 32 -t 16 --no-batch-prefill
./bazel-bin/rattle_llm_cli bench "$QWEN3_MODEL" --prompt "$PROMPT" --chat --no-think --gen-tokens 32 -t 16 --stream
./bazel-bin/rattle_llm_cli bench "$QWEN3_MODEL" --prompt "$PROMPT" --chat --no-think --gen-tokens 4 --ref
```

---

## 6. Real Qwen2.5-Coder-3B (`Q4_K_M`) Cross-Verification vs. `llama.cpp`, `--stream` RSS & Logits Parity

Set `CODER_MODEL=/path/to/qwen2.5-coder-3b-instruct-q4_k_m.gguf`:

```bash
PROMPT="Write a concise Python function to check if a number is prime."

# 1. Run rattle-llm (16T) and capture exact prompt_ids & gen_ids:
OUT_RT="$(./bazel-bin/rattle_llm_cli bench "$CODER_MODEL" --prompt "$PROMPT" --chat --gen-tokens 32 -t 16)"
printf '%s\n' "$OUT_RT"
PROMPT_IDS="$(printf '%s\n' "$OUT_RT" | awk -F= '$1=="prompt_ids"{print $2}')"
GEN_RT="$(printf '%s\n' "$OUT_RT" | awk -F= '$1=="gen_ids"{print $2}')"

# 2. Cross-verify 32/32 greedy tokens against llama.cpp on the exact same prompt_ids:
OUT_LLAMA="$(python3 bench/llama_cpp_bench.py --model "$CODER_MODEL" --prompt-ids "$PROMPT_IDS" --gen-tokens 32 -t 16)"
printf '%s\n' "$OUT_LLAMA"
GEN_LLAMA="$(printf '%s\n' "$OUT_LLAMA" | awk -F= '$1=="gen_ids"{print $2}')"
test "$GEN_RT" = "$GEN_LLAMA" && echo "32/32 greedy token match vs llama.cpp!"

# 3. Compare in-RAM vs --stream logits summary (STEP0_TOP_ID, STEP0_TOP_BITS, STEP0_FIRST8, GEN_IDS):
# Note: --dump-logits reports step-0 top logit bits and the first 8 logits (summary check, not full vocab dump).
./bazel-bin/rattle_llm_cli generate "$CODER_MODEL" --prompt "Hello world" --max-tokens 4 -t 16 --dump-logits 2> /tmp/ram_logits.err >/dev/null
./bazel-bin/rattle_llm_cli generate "$CODER_MODEL" --prompt "Hello world" --max-tokens 4 -t 16 --stream --dump-logits 2> /tmp/stream_logits.err >/dev/null
diff -u /tmp/ram_logits.err /tmp/stream_logits.err && echo "RAM vs --stream summary logits & GEN_IDS identical!"
rm -f /tmp/ram_logits.err /tmp/stream_logits.err

# 4. Measure Peak RSS (inspect vs --stream vs in-RAM) via Python wait4().ru_maxrss:
python3 - "$CODER_MODEL" << 'PY'
import os, subprocess, sys
cli, model = "./bazel-bin/rattle_llm_cli", sys.argv[1]
for label, args in [
    ("inspect", [cli, "inspect", model]),
    ("stream",  [cli, "generate", model, "--prompt", "Hello", "--max-tokens", "4", "-t", "16", "--stream"]),
    ("in-RAM",  [cli, "generate", model, "--prompt", "Hello", "--max-tokens", "4", "-t", "16"]),
]:
    p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _, status, ru = os.wait4(p.pid, 0)
    assert status == 0, f"{label} failed: {status}"
    print(f"{label:8s} peak_rss={ru.ru_maxrss / 1024:.2f} MiB")
PY
```

---

## 7. Real Qwen3-30B-A3B (`Q4_K_M`, 128-Expert MoE), `--live` Streaming, Sampler & Opt-In AVX-512 VNNI

Set `MOE_MODEL=/path/to/Qwen3-30B-A3B-Q4_K_M.gguf`:

```bash
# 1. O(header)-RAM inspect (~37 MiB Peak RSS on 17.28 GiB GGUF):
./bazel-bin/rattle_llm_cli inspect "$MOE_MODEL"

# 2. Coding prompt (Prompt A) — compare RAM batched, --no-batch-prefill, --stream, and opt-in AVX-512:
PA="Write a concise Python function to check if a number is prime."
./bazel-bin/rattle_llm_cli generate "$MOE_MODEL" --prompt "$PA" --chat --no-think --max-tokens 32 -t 16 --live --dump-logits --dump-ids
./bazel-bin/rattle_llm_cli generate "$MOE_MODEL" --prompt "$PA" --chat --no-think --max-tokens 32 -t 16 --no-batch-prefill --live --dump-ids
./bazel-bin/rattle_llm_cli generate "$MOE_MODEL" --prompt "$PA" --chat --no-think --max-tokens 32 -t 16 --stream --live --dump-ids
./bazel-bin/rattle_llm_cli_avx512 generate "$MOE_MODEL" --prompt "$PA" --chat --no-think --max-tokens 32 -t 16 --live --dump-ids

# 3. Chinese reasoning prompt (Prompt B) with --live UTF-8 streaming & seeded stochastic sampling:
PB="用一句话解释什么是形式化验证。"
./bazel-bin/rattle_llm_cli generate "$MOE_MODEL" --prompt "$PB" --chat --no-think --max-tokens 32 -t 16 --live --dump-ids
./bazel-bin/rattle_llm_cli generate "$MOE_MODEL" --prompt "$PB" --chat --no-think --max-tokens 24 -t 16 --stream --live \
  --temp 0.6 --top-k 40 --top-p 0.95 --repeat-penalty 1.05 --seed 42 --dump-ids

# 4. Opt-in manual AVX-512 VNNI unit & CLI regression tests (excluded from `bazel test //...`; requires x86-64-v4 + avx512vbmi + avx512_vbmi2 + avx512_vnni + avx512_vpopcntdq):
bazel test //tests:conformance_avx512_test //tests:cli_regression_test_avx512 --nocache_test_results --test_output=all
```

---

## 8. Real Qwen4-35B-A3B (`Q4_K_M`, 3-Shard `qwen4exp`) & Direct Cross-Backend CI

Set `QWEN4_MODEL=/path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`:

```bash
# 1. O(header)-RAM multi-shard inspect (validates split.no/split.count/split.tensors.count & tensor uniqueness):
# Expected: status=OK, arch=qwen4exp, split_count=3, file_bytes=32897838496, gguf_version=3, tensor_count=882
./bazel-bin/rattle_llm_cli inspect "$QWEN4_MODEL"
./bazel-bin/rattle_llm_cli_avx512 inspect "$QWEN4_MODEL"

# 2. Prompt A (Coding, 29p/64g) — Tier 2 bit-exact across v3/avx512 & 16T/32T (STEP0_TOP_BITS=1102227971),
#    64/64 exact greedy match vs mainline llama.cpp:
PROMPT_A=$'<|im_start|>user\nWrite a concise Python function is_prime(n) and explain its complexity in one sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
./bazel-bin/rattle_llm_cli generate "$QWEN4_MODEL" --prompt "$PROMPT_A" --max-tokens 64 -t 32 --dump-logits --dump-ids
./bazel-bin/rattle_llm_cli_avx512 generate "$QWEN4_MODEL" --prompt "$PROMPT_A" --max-tokens 64 -t 32 --dump-logits --dump-ids

# 3. Prompt B (Completion, 5p/8g) — Tier 2 bit-exact across RAM / --batch-size 2 / --no-batch-prefill / --stream / avx512
#    (STEP0_TOP_BITS=1099386541, GEN_IDS=11751,13,561,6511,314,9338,369,524), 8/8 exact vs llama.cpp:
for extra in "" "--batch-size 2" "--no-batch-prefill" "--stream"; do
  ./bazel-bin/rattle_llm_cli generate "$QWEN4_MODEL" --prompt "The capital of France is" --max-tokens 8 -t 16 $extra --dump-logits --dump-ids
done

# 4. Prompt C (Chinese --chat --no-think, 21p to EOS) — STEP0_TOP_BITS=1105869383, GEN_IDS=109705 (巴黎), zero <think> leak:
./bazel-bin/rattle_llm_cli tokenize "$QWEN4_MODEL" --prompt "法国的首都是哪里？只回答城市名。" --chat --no-think
./bazel-bin/rattle_llm_cli generate "$QWEN4_MODEL" --prompt "法国的首都是哪里？只回答城市名。" --chat --no-think --max-tokens 32 -t 32 --dump-logits --dump-ids

# 5. Direct cross-backend CI regression suite (passes --other-cli //:rattle_llm_cli to compare v3 vs avx512
#    on single-file, 3-shard, and near-tie QSA synthetic qwen4exp models):
bazel test //tests:conformance_avx512_test //tests:cli_regression_test_avx512 --nocache_test_results --test_output=all
```

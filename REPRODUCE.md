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
  - `llama-cpp-python` (wrapping upstream `llama.cpp`) for strict 4-engine benchmark comparison
  - Official Qwen2.5-0.5B-Instruct Q8_0 GGUF model (stored **outside** this repository):
    - File: `qwen2.5-0.5b-instruct-q8_0.gguf` (`675,710,816` bytes)
    - SHA-256: `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e`
    - Download: `https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf`

---

## 1. Verify Frozen Spec Integrity & Zero-Escape Audit (No Rattle Needed)

```bash
# Frozen spec SHA-256 must match exactly:
printf '%s  specs/LlmSpec.antt\n' 019b34d0ee7e42fa38b15b0f7d0910079c6bf89ad6a7c366adadf91febaf3290 \
  | sha256sum -c -

# Zero proof escapes / unsafe / #[partial] / proved = False / unproved / axioms across code & BUILD files:
python3 - << 'PY'
import os, re, sys
pat = re.compile(r'\b(unsafe|admit|sorry|axioms?|unproved|trust_me|unchecked)\b|#\[partial\]|\bproved\s*=\s*False\b')
roots = ["src", "specs", "proofs", "smoke", "tests", "BUILD.bazel", "MODULE.bazel"]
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

# Fail-closed benchmark validator & strict 4-engine regression suite (9 positive/negative tests):
bash bench/test_gate.sh
```

---

## 2. Build, Machine-Prove All AnTT Theorems & Run All Unit/Conformance Tests

```bash
bazel build //...
bazel test //... --nocache_test_results --test_output=all

# Verify zero unproved or axiom artifacts in bazel-bin/:
test -z "$(find bazel-bin/ -name '*.unproved' -o -name '*.axioms')"

# Verify static-PIE binary footprint:
ls -lh bazel-bin/rattle_llm_cli
file bazel-bin/rattle_llm_cli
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

## 4. Real Qwen2.5-0.5B-Instruct Inference & Differential Cross-Verification

Set `MODEL=/path/to/qwen2.5-0.5b-instruct-q8_0.gguf`:

```bash
# Inspect model structure, budgets & Qwen2/GPT-2 metadata compatibility:
./bazel-bin/rattle_llm_cli inspect "$MODEL"

# Generate English & Chinese responses:
./bazel-bin/rattle_llm_cli generate "$MODEL" \
  --prompt "What is 2+2? Answer in one sentence." --chat --max-tokens 32 --threads 16
./bazel-bin/rattle_llm_cli generate "$MODEL" \
  --prompt "用一句话介绍什么是形式化验证。" --chat --max-tokens 48 --threads 16

# M1 GGUF/tokenizer + adversarial 320 MiB RLIMIT_AS Python verification:
python3 tests/verify_m1_real.py --probe ./bazel-bin/tests/m1_probe --model "$MODEL"

# M2 independent NumPy reference forward-pass cross-verification (EN + ZH logits & greedy tokens):
python3 tests/verify_m2_ref.py --cli ./bazel-bin/rattle_llm_cli --model "$MODEL"
```

---

## 5. Apples-to-Apples Benchmark vs. Native C11 OpenMP & `llama.cpp`

```bash
# Strict 4-engine mode (default): runs rattle_llm_ref (t=1), rattle_llm_fast (t=1,8,16),
# c_q8 (t=1,8,16), and llama_cpp (t=1,8,16), failing closed if llama_cpp is unavailable:
bash bench/run.sh "$MODEL"

# Optional non-release 3-engine subset when llama-cpp-python is not installed:
bash bench/run.sh --allow-missing-llama-cpp "$MODEL"
```

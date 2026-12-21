#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# End-to-end apples-to-apples benchmark: rattle-llm vs Native C11 OpenMP vs llama.cpp.
# Defaults to strict 4-engine mode (fails closed if llama_cpp / NumPy is unavailable).
# Pass --allow-missing-llama-cpp (or ALLOW_MISSING_LLAMA_CPP=1) to opt into the 3-engine subset.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MODEL="${MODEL:-}"
REQUIRE_LLAMA_CPP="${REQUIRE_LLAMA_CPP:-1}"
if [ "${ALLOW_MISSING_LLAMA_CPP:-0}" = "1" ]; then
  REQUIRE_LLAMA_CPP=0
fi

while [ "$#" -gt 0 ]; do
  case "$1" in
    --require-llama-cpp|--strict)
      REQUIRE_LLAMA_CPP=1
      shift
      ;;
    --allow-missing-llama-cpp)
      REQUIRE_LLAMA_CPP=0
      shift
      ;;
    --)
      shift
      break
      ;;
    -*)
      echo "ERR: unknown flag: $1" >&2
      echo "Usage: $0 [--require-llama-cpp|--allow-missing-llama-cpp] <model.gguf>" >&2
      exit 2
      ;;
    *)
      if [ -z "$MODEL" ]; then
        MODEL="$1"
      else
        echo "ERR: unexpected positional argument: $1" >&2
        exit 2
      fi
      shift
      ;;
  esac
done

WORK_TMPDIR="$(mktemp -d)"
trap 'rm -rf "$WORK_TMPDIR"' EXIT

OUT_JSON="${OUT_JSON:-$WORK_TMPDIR/rattle_llm_bench_results.json}"
PROMPT="${PROMPT:-What is 2+2? Answer in one sentence.}"
GEN_TOKENS="${GEN_TOKENS:-16}"
CLI="${CLI:-$REPO_ROOT/bazel-bin/rattle_llm_cli}"
C_BIN="$WORK_TMPDIR/c_qwen2_bench"

if [ ! -f "$MODEL" ]; then
  echo "ERR: model file not found: $MODEL" >&2
  exit 2
fi
if [ ! -x "$CLI" ]; then
  echo "ERR: CLI binary not found (run 'bazel build //:rattle_llm_cli' first): $CLI" >&2
  exit 2
fi

HAS_LLAMA=0
if PYTHONPATH="${PYTHONPATH:-}" python3 -c "import llama_cpp" >/dev/null 2>&1; then
  HAS_LLAMA=1
elif [ "$REQUIRE_LLAMA_CPP" = "1" ]; then
  echo "ERR: strict 4-engine benchmark requires importable 'llama_cpp' (and its dependencies such as numpy)." >&2
  echo "     Configure PYTHONPATH for llama-cpp-python, or pass --allow-missing-llama-cpp for a non-release 3-engine run." >&2
  exit 2
else
  echo "WARNING: 'llama_cpp' unavailable; running 3-engine subset (--allow-missing-llama-cpp)." >&2
fi

gcc -O3 -march=native -fopenmp "$SCRIPT_DIR/c_qwen2_bench.c" -lm -o "$C_BIN"

python3 - "$MODEL" "$CLI" "$C_BIN" "$SCRIPT_DIR/llama_cpp_bench.py" "$PROMPT" "$GEN_TOKENS" "$OUT_JSON" "$HAS_LLAMA" << "PY"
import json, os, subprocess, sys

model, cli, c_bin, llama_py, prompt, gen_tokens_s, out_json, has_llama_s = sys.argv[1:]
gen_tokens = int(gen_tokens_s)
has_llama = has_llama_s == "1"

def parse_kv(text: str):
    d = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            d[k.strip()] = v.strip()
    return d

def run_cmd(cmd, env=None):
    p = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
    return parse_kv(p.stdout)

cli_bytes = os.path.getsize(cli)
c_bytes = os.path.getsize(c_bin)

rows = []

# 1. rattle-llm reference (t=1)
kv_ref = run_cmd([cli, "bench", model, "--prompt", prompt, "--chat", "--gen-tokens", str(gen_tokens), "--ref"])
prompt_ids_str = kv_ref["prompt_ids"]
prompt_ids = [int(x) for x in prompt_ids_str.split(",") if x]
prompt_tokens = len(prompt_ids)

def mk_row(engine, threads, kv, bin_bytes):
    return {
        "engine": engine,
        "threads": threads,
        "prompt_tokens": int(kv["prompt_tokens"]),
        "gen_tokens": int(kv["gen_tokens"]),
        "prompt_ms": float(kv["prompt_ms"]),
        "prompt_tok_s": float(kv["prompt_tok_s"]),
        "gen_ms": float(kv["gen_ms"]),
        "gen_tok_s": float(kv["gen_tok_s"]),
        "binary_bytes": int(bin_bytes),
        "step0_top_id": int(kv["step0_top_id"]),
        "step0_top_val": float(kv["step0_top_val"]),
        "gen_ids": [int(x) for x in kv["gen_ids"].split(",") if x],
    }

rows.append(mk_row("rattle_llm_ref", 1, kv_ref, cli_bytes))

# 2. rattle-llm fast (t=1, 8, 16)
for t in (1, 8, 16):
    kv = run_cmd([cli, "bench", model, "--prompt", prompt, "--chat", "--gen-tokens", str(gen_tokens), "--threads", str(t)])
    rows.append(mk_row("rattle_llm_fast", t, kv, cli_bytes))

# 3. Native C11 OpenMP q8 baseline (t=1, 8, 16)
for t in (1, 8, 16):
    kv = run_cmd([c_bin, "--model", model, "--prompt-ids", prompt_ids_str, "--gen-tokens", str(gen_tokens), "--threads", str(t), "--q8"])
    rows.append(mk_row("c_q8", t, kv, c_bytes))

# 4. Real llama.cpp (required by default)
if has_llama:
    llama_env = os.environ.copy()
    for t in (1, 8, 16):
        kv = run_cmd([sys.executable, llama_py, "--model", model, "--prompt-ids", prompt_ids_str, "--gen-tokens", str(gen_tokens), "--threads", str(t)], env=llama_env)
        rows.append(mk_row("llama_cpp", t, kv, int(kv["lib_bytes"])))

report = {
    "model": os.path.basename(model),
    "model_bytes": os.path.getsize(model),
    "prompt": prompt,
    "prompt_tokens": prompt_tokens,
    "gen_tokens": gen_tokens,
    "prompt_ids": prompt_ids,
    "rows": rows,
}
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

print(f"\n| Engine | Threads | Prefill (tok/s) | Decode (tok/s) | Binary/Lib Size | Step-0 Top (id / logit) |")
print(f"| --- | ---: | ---: | ---: | ---: | --- |")
for r in rows:
    kb = r["binary_bytes"] / 1024.0
    print(f"| `{r['engine']}` | {r['threads']} | {r['prompt_tok_s']:.2f} | {r['gen_tok_s']:.2f} | {kb:.1f} KiB | `{r['step0_top_id']}` ({r['step0_top_val']:.4f}) |")
PY

if [ "$REQUIRE_LLAMA_CPP" = "1" ] || [ "$HAS_LLAMA" = "1" ]; then
  python3 "$SCRIPT_DIR/validate_results.py" --require-llama-cpp "$OUT_JSON"
else
  python3 "$SCRIPT_DIR/validate_results.py" "$OUT_JSON"
fi

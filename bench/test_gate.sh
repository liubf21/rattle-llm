#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Positive and negative regression tests for bench/validate_results.py and strict 4-engine mode.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VALIDATOR="$SCRIPT_DIR/validate_results.py"
RUN_SH="$SCRIPT_DIR/run.sh"
TMPDIR_GATE="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_GATE"' EXIT

python3 - "$TMPDIR_GATE" << "PY"
import copy, json, os, sys

d = sys.argv[1]
base = {
    "model": "qwen2.5-0.5b-instruct-q8_0.gguf",
    "prompt_tokens": 4,
    "gen_tokens": 4,
    "prompt_ids": [151644, 8948, 198, 17],
    "rows": [
        {"engine": "rattle_llm_ref",  "threads": 1,  "prompt_tokens": 4, "gen_tokens": 4, "prompt_ms": 200.0, "prompt_tok_s": 20.0,  "gen_ms": 1500.0, "gen_tok_s": 2.0,   "binary_bytes": 493000, "step0_top_id": 17, "step0_top_val": 24.6, "gen_ids": [17, 10, 17, 19]},
        {"engine": "rattle_llm_fast", "threads": 1,  "prompt_tokens": 4, "gen_tokens": 4, "prompt_ms": 100.0, "prompt_tok_s": 40.0,  "gen_ms": 210.0,  "gen_tok_s": 14.2,  "binary_bytes": 493000, "step0_top_id": 17, "step0_top_val": 24.4, "gen_ids": [17, 10, 17, 19]},
        {"engine": "rattle_llm_fast", "threads": 8,  "prompt_tokens": 4, "gen_tokens": 4, "prompt_ms": 90.0,  "prompt_tok_s": 44.4,  "gen_ms": 180.0,  "gen_tok_s": 16.6,  "binary_bytes": 493000, "step0_top_id": 17, "step0_top_val": 24.4, "gen_ids": [17, 10, 17, 19]},
        {"engine": "rattle_llm_fast", "threads": 16, "prompt_tokens": 4, "gen_tokens": 4, "prompt_ms": 75.0,  "prompt_tok_s": 53.3,  "gen_ms": 150.0,  "gen_tok_s": 20.0,  "binary_bytes": 493000, "step0_top_id": 17, "step0_top_val": 24.4, "gen_ids": [17, 10, 17, 19]},
        {"engine": "c_q8",            "threads": 1,  "prompt_tokens": 4, "gen_tokens": 4, "prompt_ms": 120.0, "prompt_tok_s": 33.3,  "gen_ms": 250.0,  "gen_tok_s": 12.0,  "binary_bytes": 39000,  "step0_top_id": 17, "step0_top_val": 24.5, "gen_ids": [17, 10, 17, 19]},
        {"engine": "c_q8",            "threads": 8,  "prompt_tokens": 4, "gen_tokens": 4, "prompt_ms": 25.0,  "prompt_tok_s": 160.0, "gen_ms": 45.0,   "gen_tok_s": 66.6,  "binary_bytes": 39000,  "step0_top_id": 17, "step0_top_val": 24.5, "gen_ids": [17, 10, 17, 19]},
        {"engine": "c_q8",            "threads": 16, "prompt_tokens": 4, "gen_tokens": 4, "prompt_ms": 15.0,  "prompt_tok_s": 266.6, "gen_ms": 30.0,   "gen_tok_s": 100.0, "binary_bytes": 39000,  "step0_top_id": 17, "step0_top_val": 24.5, "gen_ids": [17, 10, 17, 19]},
        {"engine": "llama_cpp",       "threads": 1,  "prompt_tokens": 4, "gen_tokens": 4, "prompt_ms": 12.0,  "prompt_tok_s": 333.3, "gen_ms": 85.0,   "gen_tok_s": 35.2,  "binary_bytes": 4714328,"step0_top_id": 17, "step0_top_val": 24.5, "gen_ids": [17, 10, 17, 19]},
        {"engine": "llama_cpp",       "threads": 8,  "prompt_tokens": 4, "gen_tokens": 4, "prompt_ms": 4.0,   "prompt_tok_s": 1000.0,"gen_ms": 16.0,   "gen_tok_s": 187.5, "binary_bytes": 4714328,"step0_top_id": 17, "step0_top_val": 24.5, "gen_ids": [17, 10, 17, 19]},
        {"engine": "llama_cpp",       "threads": 16, "prompt_tokens": 4, "gen_tokens": 4, "prompt_ms": 3.5,   "prompt_tok_s": 1142.8,"gen_ms": 12.0,   "gen_tok_s": 250.0, "binary_bytes": 4714328,"step0_top_id": 17, "step0_top_val": 24.5, "gen_ids": [17, 10, 17, 19]},
    ],
}

def dump(name, obj):
    with open(os.path.join(d, name), "w") as f:
        json.dump(obj, f)

dump("valid.json", base)

bad_tok = copy.deepcopy(base)
bad_tok["rows"][5]["gen_ids"][3] = 20
dump("bad_token_c.json", bad_tok)

bad_llama = copy.deepcopy(base)
bad_llama["rows"][8]["gen_ids"][2] = 99
dump("bad_token_llama.json", bad_llama)

bad_nondet = copy.deepcopy(base)
bad_nondet["rows"][3]["step0_top_val"] = 24.5
dump("bad_nondet.json", bad_nondet)

bad_missing = copy.deepcopy(base)
bad_missing["rows"] = [r for r in bad_missing["rows"] if not (r["engine"] == "rattle_llm_fast" and r["threads"] == 8)]
dump("bad_missing_row.json", bad_missing)

bad_missing_llama = copy.deepcopy(base)
bad_missing_llama["rows"] = [r for r in bad_missing_llama["rows"] if r["engine"] != "llama_cpp"]
dump("bad_missing_llama.json", bad_missing_llama)

bad_zero = copy.deepcopy(base)
bad_zero["rows"][1]["gen_tok_s"] = 0.0
dump("bad_zero_metric.json", bad_zero)

bad_bin = copy.deepcopy(base)
bad_bin["rows"][1]["binary_bytes"] = 0
dump("bad_bin_bytes.json", bad_bin)
PY

echo "[1/9] Positive test: valid 4-engine report"
python3 "$VALIDATOR" --require-llama-cpp "$TMPDIR_GATE/valid.json"

for neg in bad_token_c.json bad_token_llama.json bad_nondet.json bad_missing_row.json bad_missing_llama.json bad_zero_metric.json bad_bin_bytes.json; do
  echo "[neg] Expecting failure on $neg"
  if python3 "$VALIDATOR" --require-llama-cpp "$TMPDIR_GATE/$neg" >/dev/null 2>&1; then
    echo "ERROR: validator unexpectedly accepted $neg!" >&2
    exit 1
  fi
done

echo "[9/9] Strict fail-closed check: bench/run.sh rejects missing llama_cpp by default"
FAKE_MODEL="$TMPDIR_GATE/fake.gguf"
FAKE_CLI="$TMPDIR_GATE/fake_cli"
BLOCK_DIR="$TMPDIR_GATE/block_llama"
mkdir -p "$BLOCK_DIR"
printf 'GGUF' > "$FAKE_MODEL"
printf '#!/bin/sh\nexit 0\n' > "$FAKE_CLI"
chmod +x "$FAKE_CLI"
cat > "$BLOCK_DIR/llama_cpp.py" << 'BLOCK_PY'
raise ModuleNotFoundError("No module named 'llama_cpp' (deterministically blocked by bench/test_gate.sh)")
BLOCK_PY

# Fail loudly if we cannot establish an environment where `import llama_cpp` fails.
if PYTHONPATH="$BLOCK_DIR" PYTHONNOUSERSITE=1 python3 -c "import llama_cpp" >/dev/null 2>&1; then
  echo "ERROR: [9/9] could not isolate missing llama_cpp environment (test NOT skipped)" >&2
  exit 1
fi

set +e
ERR_OUT="$(
  unset REQUIRE_LLAMA_CPP ALLOW_MISSING_LLAMA_CPP MODEL OUT_JSON PROMPT GEN_TOKENS
  PYTHONPATH="$BLOCK_DIR" PYTHONNOUSERSITE=1 CLI="$FAKE_CLI" bash "$RUN_SH" "$FAKE_MODEL" 2>&1
)"
RC=$?
set -e
if [ "$RC" -ne 2 ]; then
  echo "ERROR: expected exit code 2 for missing llama_cpp, got $RC: $ERR_OUT" >&2
  exit 1
fi
if ! printf '%s' "$ERR_OUT" | grep -qiE "strict 4-engine benchmark requires|required dependency"; then
  echo "ERROR: exit 2 did not report strict missing llama_cpp dependency: $ERR_OUT" >&2
  exit 1
fi

echo "ALL 9 BENCHMARK GATE REGRESSION TESTS PASSED."

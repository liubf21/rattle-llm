#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed benchmark results validator for rattle-llm.

Exits 0 iff every required engine/thread configuration is present, every metric is finite
and strictly positive, binary sizes are valid, multi-threaded rattle-llm is deterministic,
and ALL engines produce the exact same greedy token sequence.
"""

import argparse
import json
import math
import sys
from typing import Any, Dict, List, Tuple


REQUIRED_THREADS = (1, 8, 16)
VOCAB_LIMIT = 1_048_576


def fail(msg: str) -> None:
    print(f"VALIDATION FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def check_positive_finite(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        fail(f"{name} must be a number, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        fail(f"{name} must be finite and > 0, got {val!r}")
    return f


def validate_row(row: Dict[str, Any], expected_prompt_tokens: int, expected_gen_tokens: int) -> Tuple[str, int]:
    engine = row.get("engine")
    if not isinstance(engine, str) or not engine:
        fail("row missing non-empty string 'engine'")
    threads = row.get("threads")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        fail(f"{engine}: invalid threads={threads!r}")

    ctx = f"{engine}(t={threads})"
    pt = row.get("prompt_tokens")
    gt = row.get("gen_tokens")
    if pt != expected_prompt_tokens:
        fail(f"{ctx}: prompt_tokens={pt} != expected {expected_prompt_tokens}")
    if gt != expected_gen_tokens:
        fail(f"{ctx}: gen_tokens={gt} != expected {expected_gen_tokens}")

    check_positive_finite(row.get("prompt_ms"), f"{ctx}.prompt_ms")
    check_positive_finite(row.get("prompt_tok_s"), f"{ctx}.prompt_tok_s")
    check_positive_finite(row.get("gen_ms"), f"{ctx}.gen_ms")
    check_positive_finite(row.get("gen_tok_s"), f"{ctx}.gen_tok_s")

    bin_bytes = row.get("binary_bytes")
    if isinstance(bin_bytes, bool) or not isinstance(bin_bytes, int) or bin_bytes <= 0:
        fail(f"{ctx}: binary_bytes must be positive int, got {bin_bytes!r}")

    top_id = row.get("step0_top_id")
    if isinstance(top_id, bool) or not isinstance(top_id, int) or top_id < 0 or top_id >= VOCAB_LIMIT:
        fail(f"{ctx}: invalid step0_top_id={top_id!r}")
    top_val = row.get("step0_top_val")
    if isinstance(top_val, bool) or not isinstance(top_val, (int, float)) or not math.isfinite(float(top_val)):
        fail(f"{ctx}: non-finite step0_top_val={top_val!r}")

    gen_ids = row.get("gen_ids")
    if not isinstance(gen_ids, list) or len(gen_ids) != expected_gen_tokens:
        fail(f"{ctx}: gen_ids must be list of length {expected_gen_tokens}")
    for idx, tid in enumerate(gen_ids):
        if isinstance(tid, bool) or not isinstance(tid, int) or tid < 0 or tid >= VOCAB_LIMIT:
            fail(f"{ctx}: invalid token id at gen_ids[{idx}]={tid!r}")
    if gen_ids[0] != top_id:
        fail(f"{ctx}: gen_ids[0]={gen_ids[0]} != step0_top_id={top_id}")

    return engine, threads


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results_json")
    ap.add_argument("--require-llama-cpp", action="store_true")
    args = ap.parse_args()

    try:
        with open(args.results_json, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        fail(f"cannot parse JSON {args.results_json}: {exc}")

    if not isinstance(data, dict):
        fail("top-level JSON must be an object")

    prompt_tokens = data.get("prompt_tokens")
    gen_tokens = data.get("gen_tokens")
    if isinstance(prompt_tokens, bool) or not isinstance(prompt_tokens, int) or prompt_tokens <= 0:
        fail(f"invalid top-level prompt_tokens={prompt_tokens!r}")
    if isinstance(gen_tokens, bool) or not isinstance(gen_tokens, int) or gen_tokens <= 0:
        fail(f"invalid top-level gen_tokens={gen_tokens!r}")

    prompt_ids = data.get("prompt_ids")
    if not isinstance(prompt_ids, list) or len(prompt_ids) != prompt_tokens:
        fail("prompt_ids missing or length mismatch with prompt_tokens")

    rows = data.get("rows")
    if not isinstance(rows, list) or not rows:
        fail("rows must be a non-empty list")

    indexed: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            fail("each row must be an object")
        key = validate_row(row, prompt_tokens, gen_tokens)
        if key in indexed:
            fail(f"duplicate benchmark row for {key}")
        indexed[key] = row

    # Required rows
    if ("rattle_llm_ref", 1) not in indexed:
        fail("missing required row ('rattle_llm_ref', 1)")
    for t in REQUIRED_THREADS:
        if ("rattle_llm_fast", t) not in indexed:
            fail(f"missing required row ('rattle_llm_fast', {t})")
        if ("c_q8", t) not in indexed:
            fail(f"missing required row ('c_q8', {t})")

    has_llama = any(eng == "llama_cpp" for (eng, _) in indexed)
    if args.require_llama_cpp or has_llama:
        for t in REQUIRED_THREADS:
            if ("llama_cpp", t) not in indexed:
                fail(f"missing required row ('llama_cpp', {t})")

    # Reference greedy token sequence
    ref_row = indexed[("rattle_llm_ref", 1)]
    ref_gen_ids: List[int] = ref_row["gen_ids"]
    ref_top_val = float(ref_row["step0_top_val"])

    # Determinism of rattle_llm_fast across thread counts
    fast_t1 = indexed[("rattle_llm_fast", 1)]
    for t in REQUIRED_THREADS:
        r = indexed[("rattle_llm_fast", t)]
        if r["gen_ids"] != fast_t1["gen_ids"]:
            fail(f"non-deterministic rattle_llm_fast gen_ids between t=1 and t={t}")
        if abs(float(r["step0_top_val"]) - float(fast_t1["step0_top_val"])) > 1e-6:
            fail(f"non-deterministic rattle_llm_fast step0_top_val between t=1 and t={t}")

    # Cross-engine greedy token equivalence (fail-closed!)
    for (eng, t), row in sorted(indexed.items()):
        if row["gen_ids"] != ref_gen_ids:
            fail(
                f"greedy token mismatch for {eng}(t={t}):\n"
                f"  got: {row['gen_ids']}\n"
                f"  ref: {ref_gen_ids}"
            )
        if abs(float(row["step0_top_val"]) - ref_top_val) > 1.0:
            fail(
                f"step0_top_val drift > 1.0 for {eng}(t={t}): "
                f"got {row['step0_top_val']} vs ref {ref_top_val}"
            )

    print(
        f"VALIDATION OK: {len(indexed)} rows verified "
        f"(exact {gen_tokens}/{gen_tokens} greedy token match across all engines)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

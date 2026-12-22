# rattle-llm

A machine-verified **Qwen2.5, Qwen3 & Qwen3-MoE CPU inference engine** written in [Rattle](https://rattle-lang.org) 0.2.0 and formally verified in **AnTT** (`#![total]` core libraries, zero `unsafe`, zero proof escapes), shipping as a **783.3 KiB (`802,104` bytes) portable `x86-64-v3` static-PIE Linux executable** with zero external runtime dependencies (plus an opt-in verified **779.6 KiB (`798,312` bytes)** AVX-512 VNNI build `//:rattle_llm_cli_avx512`).

It parses untrusted GGUF v3 model files up to **64 GiB** with overflow-safe budget guards (including `O(header)`-RAM `pread64` inspection), validates model/tokenizer compatibility fail-closed, embeds a proved byte-level Qwen2/Qwen3 BPE tokenizer, executes **`Q4_K` / `Q6_K` (`Q4_K_M`) / `Q8_0` / `F16` / `F32`** Qwen2.5, Qwen3 (decoupled `q_dim` & per-head `QK-Norm`), and **Qwen3-MoE** (3D stacked experts + Top-K softmax routing, verified end-to-end on the **17.28 GiB `Qwen3-30B-A3B-Q4_K_M`** model) via **machine-proved AVX2 (`x86-64-v3`) & opt-in AVX-512 VNNI (`vpdpbusd`) assembly micro-kernels**, **Batched Prefill GEMM with MoE expert grouping**, a zero-`unsafe` **persistent spin-barrier worker pool**, a **proved-bounds deterministic sampler** (`--temp`, `--top-k`, `--top-p`, `--repeat-penalty`, `--repeat-last-n`, `--seed`), and **`--live` real-time UTF-8 streaming output**.

---

## Verification Boundary: What Is Proved vs. Designed/Measured vs. Tested

We strictly separate machine-checked AnTT theorems from algorithmic design properties, empirical measurements, and tests.

### 1. Machine-Proved in AnTT (`#![total]` `rattle_llm`, `rattle_kernels_v3`, and opt-in `rattle_kernels_avx512`; zero `unsafe`, zero `.unproved` / `.axioms`)
Every core library module under `src/` (outside the `#![dialect(Rust)]` CLI/pool shell) and both kernel crates under `kernels/` are compiled under `#![total]` with all proof obligations discharged against frozen [`specs/LlmSpec.antt`](specs/LlmSpec.antt) (SHA-256 `019b34d0ee7e42fa38b15b0f7d0910079c6bf89ad6a7c366adadf91febaf3290`, unchanged since v0.1), frozen [`specs/V2Spec.antt`](specs/V2Spec.antt) (SHA-256 `7f8fa1c1b95275cb7dd66e38944c664cfeb9df155b331d1c8861873853653448`, unchanged since v0.2), and [`specs/V3Spec.antt`](specs/V3Spec.antt) (SHA-256 `f1c05eeb04ff2c7cb72fe91c9ed04319ab7338921d7b0af4634b087cafeccc5a`):

- **Safe GGUF v3 Binary Parser (`src/gguf.rt`, `proofs/Gguf.antt`)**:
  - Proves resource-budget enforcement before allocating tensor/KV/string/array structures (`DEFAULT_MAX_TENSORS = 4,096`, `DEFAULT_MAX_KV = 4,096`, `DEFAULT_MAX_STRING_BYTES = 1 MiB`, `DEFAULT_MAX_ARRAY_LEN = 1,048,576`, `V3_MAX_FILE_BYTES = 64 GiB`).
  - Supports both full-file `parse_gguf` and header-prefix `parse_gguf_header(header, total_file_len)`, proving `ValidGgufLayoutV3`, `ValidTensorSpanV3` (strictly `< 2^64`), and per-row quantized block alignment (`specs.tensor_row_aligned_v2`) across `F32`, `F16`, `Q8_0`, `Q4_K`, and `Q6_K`.
- **Machine-Proved Assembly Micro-Kernels & Zero-Bounds-Check Scaling Drivers (`kernels/v3/`, opt-in `kernels/avx512/`)**:
  - **`//kernels/v3:rattle_kernels_v3`** (portable `x86-64-v3`, `0` AVX-512 instructions): 7 machine-proved `asm fn` AVX2 micro-kernels (`q4k_row_dots_1x_v3`, `q4k_row_dots_4row_v3`, `q4k_row_dots_4tok_v3`, `q6k_row_dots_1x_v3`, `q6k_row_dots_4tok_v3`, `q8_0_row_dots_4row_v3`, `q8_0_row_dots_4tok_v3`) proving exact `mod 2^32` integer dot-product equivalence against pure AnTT specs, paired with 7 `#![total]` zero-bounds-check scaling drivers (`scale_*_total`).
  - **`//kernels/avx512:rattle_kernels_avx512`** (opt-in `processor = "x86-64-v4+vbmi2+vnni+vpopcntdq"`, `21` `vpdpbusd` instructions): 6 machine-proved AVX-512 VNNI `asm fn` micro-kernels (`q4k_1x`, `q4k_4row`, `q4k_4tok`, `q6k_1x`, `q8_0_4row`, `q8_0_4tok`) plus 6 `#![total]` zero-bounds-check scaling drivers.
- **Quantization & IEEE-754 Float Conversion (`src/quant.rt`, `src/quant_k.rt`, `proofs/Quant.antt`, `proofs/OpsFast.antt`)**:
  - `f16_bits_to_f32_bits` is machine-proved identical to `specs.f16_to_f32_bits` across all 65,536 IEEE-754 binary16 bit patterns; `build_f16_lut` is machine-proved to have length `65,536` and entrywise equality `lut[k] == to_f32(specs.f16_to_f32_bits k)`.
  - Proved overflow-free indexing, bounds safety, and `specs.batch_slice_start` addressing across `Q8_0`, `Q4_K`, `Q6_K`, `F16`, and `F32`.
- **Embedded Qwen2/Qwen3 GGUF-BPE Tokenizer (`src/tokenizer.rt`, `proofs/Tokenizer.antt`)**:
  - Proves `ValidTokenId(id, vocab_size)` (`id < vocab_size`), bounded expansion `encode(text).len() <= text.len()`, and panic-free byte decoding.
- **Qwen2.5, Qwen3 & Qwen3-MoE Model Binding, QK-Norm & KV-Cache (`src/model.rt`, `proofs/Model.antt`)**:
  - Proves `specs.ValidQwenConfig` (decoupled `q_dim`, Qwen2/Qwen3/Qwen3-MoE layout invariants), `specs.ValidQwen3MoEConfig`, 3D expert tensor binding (`Tensor3DRef`) with `specs.SpecExpertSliceInBounds` (`expert_slice_offset(base, e, slice_bytes) + slice_bytes <= file_len`), and `kv_offset < kv_cache_len`.
- **Proved MoE Router, Bounded Sampler & UTF-8 Streamer (`src/ops.rt`, `src/sample.rt`, `proofs/Ops.antt`)**:
  - `moe_router_topk_softmax`: machine-proved `specs.ValidTopKSelection` (`indices.len() == k`, every `idx < expert_count`, `weights.len() == k`) and `#![total]` memory safety/termination.
  - `sample_token_verified`: machine-proved `specs.ValidSampledToken` (`Some(idx) => idx < logits.len()`), `#![total]` termination/memory safety, and deterministic `SplitMix64` PRNG.
  - `Utf8StreamDecoder`: `#![total]` incremental UTF-8 decoder buffering incomplete multi-byte CJK/emoji sequences across BPE token boundaries.

### 2. Enforced in `#![total]` Code, Numerical Contract & Tested Execution Shell (Not Claimed as AnTT-Proved Arithmetic/Semantic Theorems)
- **Fail-Closed Metadata, Type & Float Semantics (Enforced in `#![total]` Code + Tested)**: Strict GGUF known-key value-type checking (`expected_known_kv_type` in `src/gguf.rt`, including `qwen3moe.*` metadata), fail-closed model/tokenizer compatibility (`general.architecture ∈ {"qwen2", "qwen3", "qwen3moe"}`, mandatory Qwen3/Qwen3-MoE `attn_q_norm`/`attn_k_norm`, `tokenizer.ggml.model == "gpt2"`, `tokenizer.ggml.pre == "qwen2"`), IEEE-754 `NaN`/`±Inf` rejection in `argmax_finite`/`moe_router_topk_softmax`/`sample_token_verified`, deterministic lowest-index tie-breaking, and stochastic sampling distributions are enforced by `#![total]` implementation and verified by unit and CLI regression tests (not discharged as AnTT semantic postconditions).
- **Tiered Numerical Equivalence Contract (Distinguishing Integer Proofs, Fast-Path Determinism & Float Tolerance)**:
  1. **Integer Micro-Kernels & `f16` LUT (Machine-Proved)**: All `asm fn` micro-kernels prove exact `mod 2^32` integer dot-product equivalence against AnTT specs; `f16_bits_to_f32_bits` / `build_f16_lut` prove exact IEEE-754 bit equality.
  2. **Fast-Path Cross-Mode & Cross-Backend Determinism (Tested)**: Across all fast modes (`-t 1`, `-t N`, batched prefill, `--no-batch-prefill`, `--stream`) and across both verified backends (`rattle_llm_cli` `x86-64-v3` and `rattle_llm_cli_avx512`), greedy outputs and `STEP0_TOP_BITS` are verified bit-exact.
  3. **Quantized Fast Path vs. `--ref` & `llama.cpp` (Bounded Float Tolerance + Benchmark Parity, NOT Universal Bit-Exactness)**: `--ref` evaluates scalar f32 dequantized weights × f32 activations, whereas the fast path quantizes activations on-the-fly to `Q8_0` (matching `llama.cpp`/`ggml`) and uses SIMD/FMA scaling/accumulation. Consequently, fast vs. `--ref` (and `rattle-llm` vs. `llama.cpp`) are **not** universally bit-exact or universally token-identical on arbitrary inputs (floating-point rounding or Q8_0 activation quantization can flip near-tied argmax tokens on synthetic fixtures or long prompts). Correctness is verified by bounded numerical tolerance (micro-kernel float tolerances, synthetic Q4_K/Q6_K MoE step-0 logit agreement, strict 4-engine `<= 1.0` logit tolerance + 16/16 greedy match) and exact greedy match on the documented real-model benchmarks below.
- **CLI, Persistent Spin-Barrier Thread Pool & `pread64` Loader (`src/cli.rt`, `src/main.rt`, `src/main_avx512.rt`, `src/pool.rt`, `src/backend_v3.rt`, `src/backend_avx512.rt`, `#![dialect(Rust)]`, zero `unsafe`)**:
  - Machine proofs cover the `#![total]` core library and assembly micro-kernel crates; CLI argument parsing, cross-thread dispatch, `pread64` I/O, outer batched-prefill buffer slicing, MoE expert-grouped batch dispatch, partitioned argmax reduction, and `--live` stdout flushing form a tested trusted execution shell.
  - Because Rattle 0.2.0 `os::linux` does not expose `mmap(2)`, `rattle_llm_cli` uses zero-`unsafe` `FileExt::read_exact_at` (`pread64`) for: (a) `O(header)`-RAM `inspect`, (b) single-allocation parallel `pread64` loading, and (c) `--stream` on-demand loading (streaming only the active `expert_used_count` experts per layer on MoE models).

---

## Real-Model Benchmarks & Cross-Verification (Intel Xeon Platinum 8582C, Linux x86-64)

### 1. Strict Four-Engine Benchmark: `Qwen2.5-0.5B-Instruct-Q8_0` (41 prompt / 16 gen tokens, 16/16 exact greedy match across all 10 rows)

| Engine | Threads | Prefill (tok/s) | Decode (tok/s) | Binary / Lib Size | Step-0 Top (ID / Logit) | Greedy Match |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `rattle_llm_ref` (`#![total]` scalar) | 1 | 4.51 | 3.30 | **783.3 KiB** (static-PIE) | `17` (24.6081) | 16/16 (ref) |
| `rattle_llm_cli` (v0.3 portable `x86-64-v3`) | 1 / 8 / **16** | 39.61 / 215.11 / **316.83** | 15.15 / 83.27 / **140.46** | **783.3 KiB** (static-PIE) | `17` (24.3617) | **16/16 exact** |
| `rattle_llm_cli_avx512` (opt-in VNNI) | 1 / 8 / **16** | 33.85 / 191.36 / **291.07** | 14.97 / 90.13 / **150.79** | **779.6 KiB** (static-PIE) | `17` (24.3617) | **16/16 exact** |
| `c_q8` (`gcc -O3 -march=native -fopenmp`) | 1 / 8 / 16 | 14.50 / 87.05 / 143.07 | 11.53 / 64.00 / 116.86 | 37.6 KiB (+glibc/libgomp) | `17` (24.5639) | **16/16 exact** |
| `llama_cpp` (`0.3.16`, `-DGGML_NATIVE=ON`) | 1 / 8 / 16 | 330.69 / 1083.02 / 1147.29 | 37.37 / 199.58 / 243.66 | 4,603.8 KiB (shared libs) | `17` (24.5261) | **16/16 exact** |

> **Measured `x86-64-v3` vs. AVX-512 VNNI Tradeoff**: On Xeon 8582C, the portable 256-bit `x86-64-v3` `rattle_llm_cli` outperforms the opt-in 512-bit `zmm` `rattle_llm_cli_avx512` build on prefill and most decode workloads in repeated measurements, while `rattle_llm_cli_avx512` is faster on 16T `Q8_0` decode (`150.79` vs. `140.46` tok/s in the benchmark table above; `146.41` vs. `143.76` tok/s in independent verification) and Prompt A 30B-A3B decode (`25.06`–`25.26` vs. `23.89` tok/s). Both builds maintain bit-exact fast-path logits; we did not collect hardware frequency/PMU counters to attribute the microarchitectural cause.

### 2. Real `Q4_K_M` Dense & MoE Models (16 Threads, RAM Mode)

| Model | Arch / Features | `rattle_llm_cli` (`v3`) Prefill / Decode | `rattle_llm_cli_avx512` Prefill / Decode | `llama.cpp 0.3.16` Prefill / Decode | Cross-Verification vs. `llama.cpp` |
| --- | --- | ---: | ---: | ---: | --- |
| **`Qwen3-1.7B-Q4_K_M`** (1.1 GB) | `qwen3`, 28L, `QK-Norm`, `Q4_K`+`Q6_K` | **86.89** / **49.09** tok/s | 78.58 / 47.94 tok/s | 336.93 / 88.40 tok/s | 32/32 exact across RAM / `--no-batch-prefill` / `--stream` / `avx512`; 13/13 through EOS (+ 32/32 on 64p bench) vs `llama.cpp` |
| **`Qwen2.5-Coder-3B-Q4_K_M`** (2.1 GB) | `qwen2`, 36L, untied `output`, `Q4_K`+`Q6_K` | **52.79** / **27.43** tok/s | 46.91 / **28.15** tok/s | 205.42 / 54.26 tok/s | **32/32 exact greedy match** across RAM / `--stream` / `avx512` / `llama.cpp` |
| **`Qwen3-30B-A3B-Q4_K_M`** (17.28 GiB) — Prompt A (Coding, 25p/32g) | `qwen3moe`, 48L, **128 experts (top-8)**, `QK-Norm` | **36.05** / **23.89** tok/s | 33.21 / **25.26** tok/s | 78.08 / 39.55 tok/s | **32/32 exact greedy match** across RAM / `--no-batch-prefill` / `--stream` / `avx512` / `llama.cpp` |
| **`Qwen3-30B-A3B-Q4_K_M`** (17.28 GiB) — Prompt B (Chinese, 20p/24g to EOS) | `qwen3moe`, 48L, **128 experts (top-8)**, `QK-Norm` | **37.46** / **25.34** tok/s | 32.37 / 23.68 tok/s | 99.20 / 39.01 tok/s | **24/24 exact match to EOS** across RAM / `--stream` / `avx512` / `llama.cpp` (clean `--live` Chinese UTF-8) |

### 3. `pread64` Peak Memory Footprint (`Qwen3-30B-A3B-Q4_K_M.gguf`, `18,556,685,824` bytes / `17.28 GiB`)

| Mode | Wall Time (Prompt A, 25p/32g) | Peak RSS | Memory Complexity / Notes |
| --- | ---: | ---: | --- |
| `inspect` (header-only `pread64`) | **0.054 s** | **37.1 MiB** | `O(header_bytes)` RAM (~477× smaller than file size) |
| `generate --stream --live` (on-demand `pread64`, 16T) | 12.306 s | **384.7 MiB** | Streams only the 8 active experts per layer (~46× smaller than file size) |
| `generate --live` in-RAM (parallel single-alloc `pread64`, 16T) | **4.407 s** (warm page cache) | 17,822.3 MiB | Single-allocation parallel `pread64` (~14.5 s cold cache, ~4.0–4.4 s warm); **23.9–25.3 tok/s** decode |

---

## Quick Start

```bash
# Build & verify all AnTT proofs (default portable x86-64-v3 + opt-in AVX-512 VNNI)
bazel build //...
bazel test //... --nocache_test_results --test_output=all

# Instant O(header)-RAM GGUF inspection (works on 17.28 GiB 30B MoE in ~37 MiB RAM)
./bazel-bin/rattle_llm_cli inspect Qwen3-30B-A3B-Q4_K_M.gguf

# Real-time streaming generation with proved-bounds deterministic sampler
./bazel-bin/rattle_llm_cli generate Qwen3-30B-A3B-Q4_K_M.gguf   --prompt "用一句话解释什么是形式化验证。"   --chat --no-think --max-tokens 64 --threads 16   --live --temp 0.6 --top-k 40 --top-p 0.95 --repeat-penalty 1.05 --seed 42

# Low-memory on-demand streaming (~385 MiB Peak RSS on 17.28 GiB Qwen3-30B-A3B!)
./bazel-bin/rattle_llm_cli generate Qwen3-30B-A3B-Q4_K_M.gguf   --prompt "Write a concise Python function to check if a number is prime."   --chat --no-think --max-tokens 64 --threads 16 --stream --live

# Optional: run opt-in manual AVX-512 VNNI tests on CPUs with x86-64-v4 + avx512vbmi + avx512_vbmi2 + avx512_vnni + avx512_vpopcntdq
bazel test //tests:conformance_avx512_test //tests:cli_regression_test_avx512 --nocache_test_results
```

See [`THREAT_MODEL.md`](THREAT_MODEL.md) for the exact TCB & verification scope, and [`REPRODUCE.md`](REPRODUCE.md) for full benchmark & test reproduction instructions.

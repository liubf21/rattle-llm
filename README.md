# rattle-llm

A machine-verified **Qwen2.5, Qwen3, Qwen3-MoE & Qwen4 (`qwen4exp`) CPU inference engine** written in [Rattle](https://rattle-lang.org) 0.2.0 and formally verified in **AnTT** (`#![total]` core libraries, zero `unsafe`, zero proof escapes), shipping as a **1,387.0 KiB (`1,420,312` bytes) portable `x86-64-v3` static-PIE Linux executable** with zero external runtime dependencies (plus an opt-in verified **1,383.7 KiB (`1,416,944` bytes)** AVX-512 VNNI build `//:rattle_llm_cli_avx512`).

It parses untrusted single-file and multi-shard GGUF v3 model files up to **64 GiB** with overflow-safe budget guards (including `O(header)`-RAM `pread64` inspection and strict multi-shard `split.no`/`split.count`/`split.tensors.count`/duplicate-tensor validation), validates model/tokenizer compatibility fail-closed, embeds a proved byte-level Qwen2/Qwen3/Qwen4 BPE tokenizer, and executes **`Q4_K` / `Q6_K` (`Q4_K_M`) / `Q8_0` / `IQ4_NL` / `BF16` / `F16` / `F32`** across:
- **Qwen2.5** (`qwen2`) & **Qwen3** (`qwen3`, decoupled `q_dim` & per-head `QK-Norm`),
- **Qwen3-MoE** (`qwen3moe`, 3D stacked experts + Top-K softmax routing, verified on 17.28 GiB `Qwen3-30B-A3B-Q4_K_M`),
- **Qwen4 (`qwen4exp`)** hybrid architecture: **Hyper-Connections** (`hc=4`), **Gated DeltaNet** (recurrent state-space layers with depthwise causal conv1d & rank-1 delta-rule updates), **Qwen Sparse Attention (QSA)** (compressed block indexer + Top-K sparse attention), **Per-Layer N-gram Embeddings (PLE / Engram)** with `IQ4_NL` table and **Lazy PLE RAM Hole (`RamWithHole`)**, and **256-expert + shared-expert MoE** (verified end-to-end on the **32.90 GB 3-shard `Qwen4-35B-A3B-Q4_K_M`** model),

using **machine-proved register-tiled `4×4` / `2×4` AVX2 (`x86-64-v3`) & opt-in AVX-512 VNNI (`vpdpbusd`) assembly micro-kernels** with `Simd<f32, 4>` `#![total]` scaling drivers, **2×4 AVX2/FMA BF16/F32 batch kernels**, **dynamic work-stealing chunked MoE**, a zero-`unsafe` **persistent spin-barrier worker pool**, a **proved-bounds deterministic sampler** (`--temp`, `--top-k`, `--top-p`, `--repeat-penalty`, `--repeat-last-n`, `--seed`), and **`--live` real-time UTF-8 streaming output**.

---

## Verification Boundary: What Is Proved vs. Designed/Measured vs. Tested

We strictly separate machine-checked AnTT theorems from algorithmic design properties, empirical measurements, and tests.

### 1. Machine-Proved in AnTT (`#![total]` `rattle_llm`, `rattle_kernels_v3`, and opt-in `rattle_kernels_avx512`; zero `unsafe`, zero `.unproved` / `.axioms`)
Every core library module under `src/` (outside the `#![dialect(Rust)]` CLI/pool shell) and both kernel crates under `kernels/` are compiled under `#![total]` with all proof obligations discharged against:
- Frozen [`specs/LlmSpec.antt`](specs/LlmSpec.antt) (`019b34d0ee7e42fa38b15b0f7d0910079c6bf89ad6a7c366adadf91febaf3290`, unchanged since v0.1),
- Frozen [`specs/V2Spec.antt`](specs/V2Spec.antt) (`7f8fa1c1b95275cb7dd66e38944c664cfeb9df155b331d1c8861873853653448`, unchanged since v0.2),
- Frozen [`specs/V3Spec.antt`](specs/V3Spec.antt) (`f1c05eeb04ff2c7cb72fe91c9ed04319ab7338921d7b0af4634b087cafeccc5a`, unchanged since v0.3),
- [`specs/V4Spec.antt`](specs/V4Spec.antt) (`f386d90f251a4c7dc04643f582b3c092c5b2b29366e9983d5c1ee11944cebed2`, v0.4 `BF16`/`IQ4_NL` tensor geometry, `ValidQwen4Config`, and `SpecPleRowIndexInBounds`).

Key machine-proved components:
- **Safe GGUF v3 Binary Parser (`src/gguf.rt`, `proofs/Gguf.antt`)**: Proves resource-budget enforcement (`DEFAULT_MAX_TENSORS = 4,096`, `DEFAULT_MAX_KV = 4,096`, `DEFAULT_MAX_STRING_BYTES = 1 MiB`, `DEFAULT_MAX_ARRAY_LEN = 1,048,576`, `V3_MAX_FILE_BYTES = 64 GiB`), `ValidGgufLayoutV3`, `ValidTensorSpanV3`, and per-row quantized block alignment (`specs.tensor_row_aligned_v4`) across `F32`, `F16`, `BF16`, `Q8_0`, `IQ4_NL`, `Q4_K`, and `Q6_K`.
- **Machine-Proved Assembly Micro-Kernels & `Simd<f32, 4>` Scaling Drivers (`kernels/v3/`, opt-in `kernels/avx512/`)**:
  - **`//kernels/v3:rattle_kernels_v3`** (portable `x86-64-v3`, `0` AVX-512 instructions): AnTT-proved `pub asm fn` kernels for `Q4_K` (`1×1`, `4×1`, `1×4`, **`4×4` `q4k_row_dots_4x4_v3`**), `Q6_K` (`1×1`, `1×4`), and `Q8_0` (`4×1`, `1×4`, **`2×4` `q8_0_row_dots_2x4_v3`**), proving exact `mod 2^32` integer dot-product equivalence against `kernels/v3/specs/Lib.antt` + zero-bounds-check `Simd<f32, 4>` `#![total]` scaling drivers (`scale_q4k_4x4_v3_total`, `scale_q8_0_2x4_signed_total`).
  - **`//kernels/avx512:rattle_kernels_avx512`** (opt-in `x86-64-v4+vbmi2+vnni+vpopcntdq`): AnTT-proved `vpdpbusd` `pub asm fn` kernels for `Q4_K` (`1×1`, `4×1`, `1×4`, **`4×4` `q4k_row_dots_4x4_vnni`**), `Q6_K` (`1×1`, `1×4`), and `Q8_0` (`4×1`, `1×4`, **`4×4` `q8_0_row_dots_4x4_vnni`**), proving exact `mod 2^32` integer dot-product equivalence against `kernels/avx512/specs/Lib.antt` + zero-bounds-check `Simd<f32, 4>` `#![total]` scaling drivers (`scale_q4k_4x4_total`, `scale_q8_0_4x4_total`).
- **Qwen4 Verified Core Primitives (`src/qwen4.rt`, `src/quant.rt`, `proofs/SpecTheorems.antt`)**:
  - `ple_hash_row`: machine-proved `SpecPleRowIndexInBounds` (`(mixed % head_vocab) + head_offset < ple_rows`) and `#![total]` overflow/bounds safety; `ple_compute_row_indices` proves `#![total]` memory safety and row-index bounds while its 64-bit XOR-multiply n-gram hash mixing formula and EOS window reset are verified by golden unit tests in `tests/src/lib.rt` (not proved as an AnTT algebraic spec).
  - `q4_gdn_recurrence_head`, `q4_gdn_l2_norm_heads`, `checked_rope_neox_partial`, `checked_bf16_matvec_slice`, `checked_bf16_batch_slice` (`2×4` AVX2/FMA), `checked_f32_batch_slice` (`2×4` AVX2/FMA), `dequantize_iq4_nl_row`, `bf16_to_f32`: `#![total]` memory safety and termination.
- **Core Library (`src/quant.rt`, `src/tokenizer.rt`, `src/ops_fast.rt`, `src/sampler.rt`, `src/utf8_stream.rt`)**:
  - `f16_bits_to_f32_bits` / `build_f16_lut`: machine-proved IEEE-754 bit equality.
  - `sample_token_verified`: machine-proved `specs.ValidSampledToken` (`Some(idx) => idx < logits.len()`), `#![total]` termination/memory safety, and deterministic `SplitMix64` PRNG.
  - `Utf8StreamDecoder`: `#![total]` incremental UTF-8 decoder buffering incomplete multi-byte CJK/emoji sequences across BPE token boundaries.

### 2. Enforced in `#![total]` Code, Tiered Numerical Contract & Tested Execution Shell
- **Fail-Closed Validation & Multi-Shard Safety**: Strict GGUF known-key value-type checking (`expected_known_kv_type`, plus `split.no`/`split.count` `UINT16` and `split.tensors.count` `UINT32`/`INT32` enforcement), unified `load_and_validate_shard_set` across `inspect` and `generate` (enforcing `split.no == 0` entry, exact `0..split_count` shard ordering, `split.count` consistency, duplicate-tensor rejection, and complete all-shard `split.tensors.count` validation rejecting zero, negative, or inconsistent declarations), unified `Qwen4Engine::validate_config` + up-front load checks enforcing all `ValidQwen4Config` and PLE preconditions (0 or 1 PLE layer within `0..n_layers`, `2 <= ngram_size <= 8`) prior to state/pool allocation, authoritative thread bound (`1..=127` for `qwen4exp`), fail-closed rejection of unsupported `--ref` on `qwen4exp` (never masquerading fast path as `--ref`), and IEEE-754 `NaN`/`±Inf` rejection.
- **Tiered Numerical Equivalence Contract**:
  1. **Tier 1 — Integer Micro-Kernels, `f16` LUT & PLE Bounds (Machine-Proved in AnTT)**: All `asm fn` micro-kernels prove exact `mod 2^32` integer dot-product equivalence; `f16_bits_to_f32_bits` / `build_f16_lut` prove exact IEEE-754 bit equality; `ple_hash_row` proves `SpecPleRowIndexInBounds`.
  2. **Tier 2 — Fast-Path Cross-Mode, Cross-Thread & Cross-Backend Determinism (Bit-Exact Across Verified Workloads)**: Fast-path reduction order is unified across per-token, batched, parallel, and streaming paths (including shared `qsa_select_positions`, `ple_apply_token`, and 8-aligned `moe_down_chunk`). Across all fast modes (`-t 1`, `-t N`, batched prefill, `--batch-size N`, `--no-batch-prefill`, `--batch-size 0`, `--stream`) and directly between `rattle_llm_cli` (`x86-64-v3`) and `rattle_llm_cli_avx512` (verified directly in the same CI run via `//tests:cli_regression_test_avx512 --other-cli`), greedy outputs and `STEP0_TOP_BITS` are verified **bit-exact** on single-file, 3-shard, and near-tie QSA synthetic `qwen4exp` CI suites as well as all four documented 35B `Qwen4-35B-A3B-Q4_K_M` workloads below.
  3. **Tier 3 — Quantized Fast Path vs. `--ref` & `llama.cpp` (Bounded Float Tolerance + Documented Benchmark Parity, NOT Universal Bit-Exactness)**: The fast path quantizes activations on-the-fly to `Q8_0` (matching `llama.cpp`/`ggml`) and uses SIMD/FMA scaling/accumulation. On `qwen2`/`qwen3`/`qwen3moe`, `--ref` evaluates scalar f32 reference weights × activations; on `qwen4exp`, `--ref` is explicitly rejected (`rc=2`) until a dedicated scalar reference exists. Floating-point rounding or `Q8_0` activation quantization can flip near-tied argmax tokens on arbitrary long prompts, so Tier 3 is verified via bounded numerical tolerances and exact greedy match on the documented golden prompts below.
- **CLI, Persistent Spin-Barrier Thread Pool & `pread64` Loader (`src/cli.rt`, `src/pool.rt`, `src/qwen4_pool.rt`, `src/backend_*.rt`, `#![dialect(Rust)]`, zero `unsafe`)**:
  - Uses zero-`unsafe` `FileExt::read_exact_at` (`pread64`) for: (a) `O(header)`-RAM `inspect`, (b) single-allocation parallel `pread64` loading, (c) **Lazy PLE RAM Hole (`RamWithHole`)** on `qwen4exp` (keeping the 11.52 GB `per_layer_token_embd.weight` `IQ4_NL` table on-disk via `pread64` while keeping all active weights in RAM — saving ~11.5 GiB RSS and cutting cold load to ~1.2–1.3s), and (d) `--stream` on-demand execution.

---

## Real-Model Benchmarks & Cross-Verification (Intel Xeon Platinum 8582C, 32C/64T, Linux x86-64)

### 1. v0.4 Flagship: `Qwen4-35B-A3B-Q4_K_M` (32.90 GB, 3-Shard `qwen4exp`, 40L = 30 GDN + 10 QSA + Layer 1 PLE + `hc=4` + 256 Experts Top-8 + 1 Shared Expert)

Reference engine: mainline `llama.cpp` (`llama-completion --no-conversation --temp 0 --top-k 1`, built from source with `-DGGML_NATIVE=ON`).

| Workload (`Qwen4-35B-A3B-Q4_K_M`, RAM Mode) | `rattle_llm_cli` (`v3`) Prefill / Decode | `rattle_llm_cli_avx512` Prefill / Decode | Mainline `llama.cpp` Prefill / Decode | Tier 2 Bit-Exact (`v3`=`avx512`) & Tier 3 Parity vs. `llama.cpp` |
| --- | ---: | ---: | ---: | --- |
| **Prompt A — Coding (29p / 64g, 16T)** | 44.89 / 23.09 tok/s | 46.94 / 23.24 tok/s | — | `STEP0_TOP_BITS=1102227971` (16T=32T=`v3`=`avx512`); **64/64 exact greedy match** vs `llama.cpp` |
| **Prompt A — Coding (29p / 64g, 32T unpinned)** | 55.35 / 31.07 tok/s | 58.08 / **32.87** tok/s | 99.6 / 31.86 tok/s | `STEP0_TOP_BITS=1102227971`; **64/64 exact greedy match** |
| **Prompt A — Coding (29p / 64g, 32T phys-core pinned)** | **72.06** / **32.80** tok/s | **73.44** / **32.91** tok/s | 93.60 / 33.89 tok/s | `STEP0_TOP_BITS=1102227971`; **64/64 exact greedy match** (172/172 chars) |
| **Prompt B — Completion (5p / 8g, 16T)** | RAM / `--batch-size 2` / `--no-batch-prefill` / `--stream` | identical (`STEP0_TOP_BITS=1099386541`) | — | **8/8 exact greedy match** vs `llama.cpp`; **100% bit-exact across RAM, `bs=2`, sequential & `--stream`** |
| **Prompt C — Chinese `--chat --no-think` (21p to EOS, 32T pinned)** | **72.18** / 30.65 tok/s | identical (`STEP0_TOP_BITS=1105869383`) | — | Exact to EOS (`巴黎`, `GEN_IDS=109705`, zero `<think>` leak, `PROMPT_IDS` tail `248068,248069`) |
| **Prompt LONG — Systems Review (142p / 32g, 32T unpinned)** | **80.47** / 30.97 tok/s | **81.17** / 30.99 tok/s | — | `STEP0_TOP_BITS=1101868013` (`v3`=`avx512` bit-exact); 8/32 greedy prefix match vs `llama.cpp` (near-tied wording at tok 8) |
| **Prompt LONG — Systems Review (142p / 32g, 32T phys-core pinned)** | **88.21** / 30.98 tok/s | **85.02** / 29.17 tok/s | 199.96 / 33.58 tok/s | `STEP0_TOP_BITS=1101868013` (`v3`=`avx512` bit-exact; **2.1× faster** than pre-`4×4` baseline `41.9 tok/s`) |

- **Cold Load & Memory Footprint (`Qwen4-35B-A3B-Q4_K_M`, 32.90 GB across 3 shards)**:
  - `rattle-llm` (`RamWithHole` Lazy PLE): **1.20–1.38 s** cold load, **~20.2 GiB** Peak RSS (~11.5 GiB PLE table served on-demand via `pread64`), vs. `llama.cpp` ~14.8 s cold load / ~37.7 GiB Peak RSS.
  - **Qwen4 Golden Prompt Fingerprints** (for reproducible Tier 2 / Tier 3 checks):
    - **Prompt A** (`29` tokens, raw `--prompt "<|im_start|>user\nWrite a concise Python function is_prime(n) and explain its complexity in one sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"`, `PROMPT_IDS=248045,846,198,7734,264,61446,12654,709,369,36951,1393,8,321,10033,1141,22373,303,799,11316,13,248046,198,248045,74455,198,248068,271,248069,271`): `STEP0_TOP_ID=71093`, `STEP0_TOP_BITS=1102227971`, 64/64 exact greedy match vs `llama.cpp`.
    - **Prompt B** (`5` tokens, raw `--prompt "The capital of France is"`): `STEP0_TOP_ID=11751`, `STEP0_TOP_BITS=1099386541`, `GEN_IDS=11751,13,561,6511,314,9338,369,524`, 8/8 exact greedy match vs `llama.cpp` and bit-exact across RAM / `--batch-size 2` / `--no-batch-prefill` / `--stream` / `avx512`.
    - **Prompt C** (`21` tokens, `--prompt "法国的首都是哪里？只回答城市名。" --chat --no-think`): `STEP0_TOP_ID=109705`, `STEP0_TOP_BITS=1105869383`, `GEN_IDS=109705` (`巴黎`).
    - **Prompt LONG** (`142` tokens, raw `--prompt "<|im_start|>user\nExplain the architecture and performance trade-offs of modern hybrid sparse transformer models that combine linear-time gated recurrent state-space layers (such as Gated DeltaNet with short depthwise causal convolutions, L2-normalized keys and queries, and rank-1 delta-rule associative memory updates) with periodic sparse full-attention layers using compressed block indexers and Mixture-of-Experts feed-forward networks. Specifically compare memory bandwidth utilization during single-token autoregressive decoding versus compute intensity during long-context prefill on multi-core x86-64 CPUs with AVX2/FMA and AVX-512 VNNI instructions. Answer in 2 concise sentences.<|im_end|>\n<|im_start|>assistant\n<think></think>"`): `STEP0_TOP_ID=332`, `STEP0_TOP_BITS=1101868013`, bit-exact across `v3` batch / `avx512` batch / `v3 --no-batch-prefill`; 8/32 greedy prefix match vs `llama.cpp`.

### 2. Strict Four-Engine Benchmark: `Qwen2.5-0.5B-Instruct-Q8_0` (v0.3 Reference Baseline, 41p / 16g, 16/16 exact greedy match)

| Engine | Threads | Prefill (tok/s) | Decode (tok/s) | Binary / Lib Size | Step-0 Top (ID / Logit) | Greedy Match |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `rattle_llm_ref` (`#![total]` scalar) | 1 | 4.51 | 3.30 | static-PIE | `17` (24.6081) | 16/16 (ref) |
| `rattle_llm_cli` (`x86-64-v3`) | 1 / 8 / **16** | 39.61 / 215.11 / **316.83** | 15.15 / 83.27 / **140.46** | **1,387.0 KiB** (v0.4 static-PIE) | `17` (24.3617) | **16/16 exact** |
| `rattle_llm_cli_avx512` (opt-in VNNI) | 1 / 8 / **16** | 33.85 / 191.36 / **291.07** | 14.97 / 90.13 / **150.79** | **1,383.7 KiB** (v0.4 static-PIE) | `17` (24.3617) | **16/16 exact** |
| `c_q8` (`gcc -O3 -march=native -fopenmp`) | 1 / 8 / 16 | 14.50 / 87.05 / 143.07 | 11.53 / 64.00 / 116.86 | 37.6 KiB (+glibc/libgomp) | `17` (24.5639) | **16/16 exact** |
| `llama_cpp` (`0.3.16`, `-DGGML_NATIVE=ON`) | 1 / 8 / 16 | 330.69 / 1083.02 / 1147.29 | 37.37 / 199.58 / 243.66 | 4,603.8 KiB (shared libs) | `17` (24.5261) | **16/16 exact** |

### 3. Real `Q4_K_M` Dense & Qwen3-MoE Models (16 Threads, RAM Mode, v0.3 Verified Matrix)

| Model | Arch / Features | `rattle_llm_cli` (`v3`) Prefill / Decode | `rattle_llm_cli_avx512` Prefill / Decode | `llama.cpp 0.3.16` Prefill / Decode | Cross-Verification vs. `llama.cpp` |
| --- | --- | ---: | ---: | ---: | --- |
| **`Qwen3-1.7B-Q4_K_M`** (1.1 GB) | `qwen3`, 28L, `QK-Norm`, `Q4_K`+`Q6_K` | **86.89** / **49.09** tok/s | 78.58 / 47.94 tok/s | 336.93 / 88.40 tok/s | 32/32 exact across RAM / `--no-batch-prefill` / `--stream` / `avx512`; 13/13 through EOS vs `llama.cpp` |
| **`Qwen2.5-Coder-3B-Q4_K_M`** (2.1 GB) | `qwen2`, 36L, untied `output`, `Q4_K`+`Q6_K` | **52.79** / **27.43** tok/s | 46.91 / **28.15** tok/s | 205.42 / 54.26 tok/s | **32/32 exact greedy match** across RAM / `--stream` / `avx512` / `llama.cpp` |
| **`Qwen3-30B-A3B-Q4_K_M`** (17.28 GiB) — Prompt A (25p/32g) | `qwen3moe`, 48L, **128 experts (top-8)**, `QK-Norm` | **36.05** / **23.89** tok/s | 33.21 / **25.26** tok/s | 78.08 / 39.55 tok/s | **32/32 exact greedy match** across RAM / `--no-batch-prefill` / `--stream` / `avx512` / `llama.cpp` |
| **`Qwen3-30B-A3B-Q4_K_M`** (17.28 GiB) — Prompt B (Chinese, 20p/24g) | `qwen3moe`, 48L, **128 experts (top-8)**, `QK-Norm` | **37.46** / **25.34** tok/s | 32.37 / 23.68 tok/s | 99.20 / 39.01 tok/s | **24/24 exact match to EOS** across RAM / `--stream` / `avx512` / `llama.cpp` |

---

## Quick Start

```bash
# Build & verify all AnTT proofs (default portable x86-64-v3 + opt-in AVX-512 VNNI)
bazel build //...
bazel test //... --nocache_test_results --test_output=all

# Optional: run opt-in manual AVX-512 VNNI tests on CPUs with x86-64-v4 + avx512vbmi + avx512_vbmi2 + avx512_vnni + avx512_vpopcntdq
bazel test //tests:conformance_avx512_test //tests:cli_regression_test_avx512 --nocache_test_results

# Instant O(header)-RAM multi-shard GGUF inspection (validates all shards, split.no, tensor uniqueness)
./bazel-bin/rattle_llm_cli inspect Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf

# Qwen4-35B-A3B real-time streaming generation (Lazy PLE RAM Hole, ~20.2 GiB RSS, ~1.2s load)
./bazel-bin/rattle_llm_cli generate Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --prompt "用一句话解释什么是形式化验证编译器。" \
  --chat --no-think --max-tokens 64 --threads 32 --live

# Architecture-aware tokenization preview (matches generate --chat --no-think across Qwen2/3/4)
./bazel-bin/rattle_llm_cli tokenize Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --prompt "法国的首都是哪里？只回答城市名。" --chat --no-think

# Low-memory on-demand streaming (works on both Qwen3-30B-A3B and 32.9 GB Qwen4-35B-A3B)
./bazel-bin/rattle_llm_cli generate Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --prompt "The capital of France is" --max-tokens 16 --threads 16 --stream --live
```

See [`THREAT_MODEL.md`](THREAT_MODEL.md) for the exact TCB & verification scope, and [`REPRODUCE.md`](REPRODUCE.md) for full benchmark & test reproduction instructions.

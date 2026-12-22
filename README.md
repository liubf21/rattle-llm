# rattle-llm

A machine-verified **Qwen2.5 & Qwen3 CPU inference engine** written in [Rattle](https://rattle-lang.org) 0.2.0 and formally verified in **AnTT** (`#![total]` core library, zero `unsafe`, zero proof escapes), shipping as a **633.0 KiB (`648,176` bytes) static-PIE x86-64 Linux executable** with zero external runtime dependencies.

It parses untrusted GGUF v3 model files with overflow-safe budget guards (including `O(header)`-RAM `pread64` inspection), validates model/tokenizer compatibility fail-closed, embeds a proved byte-level Qwen2/Qwen3 BPE tokenizer, executes **`Q4_K` / `Q6_K` (`Q4_K_M`) / `Q8_0` / `F16` / `F32`** Qwen2.5 & Qwen3 Transformer layers (including Qwen3 decoupled `q_dim` and per-head `QK-Norm`, as well as non-32-aligned `F32`/`F16` dimensions) with AVX2 SIMD, **Batched Prefill GEMM**, a zero-`unsafe` **persistent spin-barrier worker pool**, fail-closed non-finite logit detection, and parallel / `--stream` `pread64` weight loading.

---

## Verification Boundary: What Is Proved vs. Designed/Measured vs. Tested

We strictly separate machine-checked AnTT theorems from algorithmic design properties, empirical measurements, and tests.

### 1. Machine-Proved in AnTT (`#![total]` `rattle_llm` library, zero `unsafe`, zero `.unproved` / `.axioms`)
Every core library module under `src/` (outside the `#![dialect(Rust)]` CLI and worker-pool shell `src/main.rt` + `src/pool.rt`) is compiled under `#![total]` with all proof obligations discharged against frozen [`specs/LlmSpec.antt`](specs/LlmSpec.antt) (SHA-256 `019b34d0ee7e42fa38b15b0f7d0910079c6bf89ad6a7c366adadf91febaf3290`, unchanged since v0.1) and [`specs/V2Spec.antt`](specs/V2Spec.antt) (SHA-256 `7f8fa1c1b95275cb7dd66e38944c664cfeb9df155b331d1c8861873853653448`):

- **Safe GGUF v3 Binary Parser (`src/gguf.rt`, `proofs/Gguf.antt`)**:
  - Validates resource budgets before allocating the corresponding tensor/KV/string/array structures against frozen spec budgets (`DEFAULT_MAX_TENSORS = 4,096`, `DEFAULT_MAX_KV = 4,096`, `DEFAULT_MAX_STRING_BYTES = 1 MiB`, `DEFAULT_MAX_ARRAY_LEN = 1,048,576`, `DEFAULT_MAX_FILE_BYTES = 16 GiB`).
  - Supports both full-file `parse_gguf` and header-prefix `parse_gguf_header(header, total_file_len)`, proving `ValidGgufLayout`, `ValidTensorSpan`, and per-row quantized block alignment (`specs.tensor_row_aligned_v2`) across all 5 storage types (`F32`, `F16`, `Q8_0`, `Q4_K`, `Q6_K`).
- **Quantization & IEEE-754 Float Conversion (`src/quant.rt`, `src/quant_k.rt`, `proofs/Quant.antt`, `proofs/OpsFast.antt`)**:
  - `f16_bits_to_f32_bits` is machine-proved identical to `specs.f16_to_f32_bits` across all 65,536 IEEE-754 binary16 bit patterns; `build_f16_lut` is machine-proved to have length `65,536` and entrywise equality `lut[k] == to_f32(specs.f16_to_f32_bits k)`.
  - Proved overflow-free indexing, bounds safety, and `specs.batch_slice_start` addressing for `Q8_0` (34 B / 32 elems), `Q4_K` (144 B / 256 elems), `Q6_K` (210 B / 256 elems), `F16`, and `F32`, including single-token row-range kernels and Batched Prefill GEMM kernels (`q4_k_batch_rows_q8`, `q6_k_batch_rows_q8`, `q8_0_batch_rows_q8`, `f16_batch_rows`, `f32_batch_rows`).
- **Embedded Qwen2/Qwen3 GGUF-BPE Tokenizer (`src/tokenizer.rt`, `proofs/Tokenizer.antt`)**:
  - Fail-closed validation of `tokenizer.ggml.model == "gpt2"` and `tokenizer.ggml.pre == "qwen2"`, proved `ValidTokenId(id, vocab_size)` (`id < vocab_size`), bounded expansion `encode(text).len() <= text.len()`, and panic-free byte decoding.
- **Qwen2.5 & Qwen3 Model Binding, QK-Norm & KV-Cache (`src/model.rt`, `proofs/Model.antt`)**:
  - Fail-closed validation of `general.architecture` (`"qwen2"` or `"qwen3"`), explicit `key_length`/`value_length` positivity and equality checks (distinguishing absent metadata from explicit `0`), `specs.ValidQwenConfig` supporting decoupled `q_dim = n_heads * head_dim != dim` (verified on synthetic decoupled Qwen3 fixtures; real Qwen3-4B weights are not part of the tested benchmark set), mandatory per-head `attn_q_norm` / `attn_k_norm` on Qwen3, tied or untied `output.weight`, and `kv_offset(layer, pos, kv_head, d) < kv_cache_len`.
- **Transformer Operators & Fast Path (`src/ops.rt`, `src/forward.rt`, `src/ops_fast.rt`)**:
  - Proves zero out-of-bounds accesses, zero scalar integer overflow/division-by-zero, `argmax < logits.len()` and `argmax_finite` (`Some(idx) => idx < logits.len()`) index-bounds safety, and `#![total]` termination for all library kernels.

### 2. Designed & Tested Execution Shell (Not Claimed as AnTT-Proved Arithmetic/Runtime Theorems)
- **Fail-Closed Non-Finite Logits Semantics**: AnTT proves index-bounds safety and termination for `argmax_finite`, while IEEE-754 `NaN`/`±Inf` rejection semantics and deterministic lowest-index tie-breaking (unified across `--ref`, single-threaded, partitioned multi-threaded, `--dump-logits`, and `--stream` paths) are enforced by implementation and verified by conformance and CLI regression tests.
- **AVX2 SIMD Integer Arithmetic Exactness**: `Q8_0` (`i8 × i8 → i16 → i32`), `Q4_K` (`u4 × i8 → i16 → i32` via native AVX2 `vpsraw`), and `Q6_K` (`i6 × i8 → i16 → i32`) keep all products strictly inside `i16` before widening to `i32` with zero wraparound, verified by conformance tests and real-model cross-checks.
- **CLI, Persistent Spin-Barrier Thread Pool & `pread64` Loader (`src/main.rt`, `src/pool.rt`, `#![dialect(Rust)]`, zero `unsafe`)**:
  - Machine proofs cover the `#![total]` core library kernels and their contracts; CLI orchestration, cross-thread dispatch, `pread64` I/O, outer batched-prefill buffer slicing, and partitioned argmax reduction form a tested trusted execution shell.
  - Spawns `threads - 1` OS workers once per run via `std::thread::scope` and dispatches row ranges into the `#![total]` library kernels using an atomic `epoch`/`done` spin-barrier with yield fallback (consistent non-finite logit rejection across `-t 1`, multi-threaded argmax, `--dump-logits`, `--stream`, and `--ref`).
  - Because Rattle 0.2.0 `os::linux` does not expose the `mmap(2)` syscall (per Rattle `docs/REFERENCE.md`), `rattle_llm_cli` uses zero-`unsafe` `FileExt::read_exact_at` (`pread64`) for: (a) `O(header)`-RAM `inspect`, (b) single-allocation parallel `pread64` loading (eliminating `fs::read` 2× realloc peaks), and (c) `--stream` on-demand tensor streaming with memory complexity `O(max_tensor_bytes + KV_cache + batch_scratch + tokenizer_state)`.

---

## Real-Model Benchmarks & Cross-Verification (Intel Xeon Platinum 8582C, Linux x86-64)

### 1. Strict Four-Engine Benchmark: `Qwen2.5-0.5B-Instruct-Q8_0` (41 prompt / 16 gen tokens, 16/16 exact greedy match across all 10 rows)

| Engine | Threads | Prefill (tok/s) | Decode (tok/s) | Binary / Lib Size | Step-0 Top (ID / Logit) | Greedy Match |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `rattle_llm_ref` (`#![total]` scalar) | 1 | 4.53 | 3.32 | **633.0 KiB** (static-PIE) | `17` (24.6081) | 16/16 (ref) |
| `rattle_llm_fast` (v0.2 pool + batched) | 1 | **20.20** | **12.00** | **633.0 KiB** (static-PIE) | `17` (24.3617) | **16/16 exact** |
| `rattle_llm_fast` (v0.2 pool + batched) | 8 | **127.70** | **80.22** | **633.0 KiB** (static-PIE) | `17` (24.3617) | **16/16 exact** |
| `rattle_llm_fast` (v0.2 pool + batched) | 16 | **214.82** | **125.37** | **633.0 KiB** (static-PIE) | `17` (24.3617) | **16/16 exact** |
| `c_q8` (`gcc -O3 -march=native -fopenmp`) | 1 / 8 / 16 | 15.60 / 90.29 / 136.74 | 11.42 / 65.31 / 103.27 | 37.6 KiB (+glibc/libgomp) | `17` (24.5639) | **16/16 exact** |
| `llama_cpp` (`0.3.16`, `-DGGML_NATIVE=ON`) | 1 / 8 / 16 | 337.93 / 1031.24 / 1232.09 | 36.24 / 198.81 / 237.20 | 4,603.8 KiB (shared libs) | `17` (24.5261) | **16/16 exact** |

Compared to v0.1 (`20.96` prefill / `22.49` decode at 16T), v0.2 achieves ~10× faster prefill and ~5.5× faster decode, outperforming our `-O3 -march=native -fopenmp` C11 baseline at 1, 8, and 16 threads on both prefill and decode, and reaching roughly half to two-thirds of AVX-512 VNNI `llama.cpp` 16T decode depending on host load (`llama.cpp` throughput varies noticeably across runs, so single-run ratios are illustrative measurements rather than fixed guarantees).

### 2. Real `Q4_K_M` Models: `Qwen3-1.7B` & `Qwen2.5-Coder-3B-Instruct`

| Model | Arch / Features | Threads | Prefill (tok/s) | Decode (tok/s) | Cross-Verification |
| --- | --- | ---: | ---: | ---: | --- |
| **`Qwen3-1.7B-Q4_K_M`** (1.1 GB) | `qwen3`, 28L, `QK-Norm`, `Q4_K`+`Q6_K` | 1 / 8 / **16** | 4.24 / 28.80 / **50.82** | 3.01 / 21.49 / **37.44** | 32/32 exact across `t=1/8/16`, `--no-batch-prefill`, `--stream`; 4/4 match vs `--ref` |
| **`Qwen2.5-Coder-3B-Instruct-Q4_K_M`** (2.1 GB) | `qwen2`, 36L, untied `output`, `Q4_K`+`Q6_K` | 1 / 8 / **16** | 2.22 / 15.76 / **29.51** | 1.81 / 12.86 / **23.46** | **32/32 exact greedy token match vs `llama.cpp 0.3.16`** |

### 3. `pread64` Peak Memory Footprint (`Qwen2.5-Coder-3B-Instruct-Q4_K_M`, 2,104,932,800 bytes)

| Mode | Wall Time | Peak RSS | Memory Complexity / Notes |
| --- | ---: | ---: | --- |
| `inspect` (header-only `pread64`) | **0.056 s** | **37.0 MiB** | `O(header_bytes)` RAM; reads header prefix only |
| `generate --stream` (on-demand `pread64`, 16T) | 1.525 s | **317.6 MiB** | `O(max_tensor_bytes + KV_cache + batch_scratch + tokenizer_state)` (~6.5× less peak RSS than in-RAM on Coder-3B) |
| `generate` in-RAM (parallel single-alloc `pread64`, 16T) | **0.611 s** | 2,067.4 MiB | `O(file_bytes + KV_cache + batch_scratch + tokenizer_state)`; no 2× `fs::read` reallocation spike |

---

## Quick Start

```bash
bazel build //...
bazel test //... --nocache_test_results --test_output=all

# Instant O(header)-RAM GGUF inspection
./bazel-bin/rattle_llm_cli inspect Qwen3-1.7B-Q4_K_M.gguf

# Fast Qwen3-1.7B Q4_K_M generation (16 threads, persistent pool + batched prefill)
./bazel-bin/rattle_llm_cli generate Qwen3-1.7B-Q4_K_M.gguf \
  --prompt "Write a concise Python function to check if a number is prime." \
  --chat --no-think --max-tokens 64 --threads 16

# Low-memory on-demand pread64 streaming mode: O(max_tensor_bytes + KV_cache + batch_scratch + tokenizer_state)
./bazel-bin/rattle_llm_cli generate qwen2.5-coder-3b-instruct-q4_k_m.gguf \
  --prompt "Write a concise Python function to check if a number is prime." \
  --chat --max-tokens 64 --threads 16 --stream
```

See [`THREAT_MODEL.md`](THREAT_MODEL.md) for the exact TCB & verification scope, and [`REPRODUCE.md`](REPRODUCE.md) for full benchmark & test reproduction instructions.

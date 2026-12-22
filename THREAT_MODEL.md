# Threat Model & Trusted Computing Base (TCB)

## 1. Security Goals

`rattle-llm` is designed to parse and execute untrusted **GGUF v3** model files and untrusted user prompt bytes without memory corruption, undefined behavior, out-of-bounds tensor/KV-cache reads or writes, scalar integer overflow, incompatible-architecture confusion, non-finite logit ambiguity, or attacker-controlled pre-allocation memory bombs.

## 2. Adversary Model

We consider an adversary who can supply:
1. **Arbitrary / Malicious GGUF Files** (passed to `inspect_model_bytes`, `parse_gguf`, `parse_gguf_header`, `Qwen2Engine::from_gguf_bytes`, or `rattle_llm_cli inspect/generate/bench`), including:
   - Truncated headers, truncated KV arrays, or truncated tensor tables.
   - Inflated `tensor_count` (`> 4,096`), `kv_count` (`> 4,096`), nested array lengths (`> 1,048,576`), or string lengths (`> 1,048,576` bytes) attempting gigabyte allocations from a tiny file.
   - Overflowing tensor dimensions (`dims[0] * dims[1] * ...`), per-row misaligned quantized dimensions (`dim0 % 32 != 0` for `Q8_0`, `dim0 % 256 != 0` for `Q4_K`/`Q6_K`), misaligned or out-of-bounds tensor `rel_offset`, or unsupported `ggml_type` values.
   - Incompatible model or tokenizer metadata (`general.architecture` outside `{"qwen2", "qwen3", "qwen3moe"}`, `tokenizer.ggml.model != "gpt2"`, `tokenizer.ggml.pre != "qwen2"`).
   - Malformed Qwen2/Qwen3/Qwen3-MoE architecture hyperparameters (including wrong-type or out-of-range `expert_count`, `expert_used_count`, `expert_feed_forward_length`, or 3D expert tensor shape mismatches) (`n_heads = 0`, `n_kv_heads = 0`, `n_heads % n_kv_heads != 0`, odd `head_dim`, explicit `key_length = 0` or `value_length = 0`, `key_length != value_length`, missing Qwen3 `key_length` or `attn_q_norm`/`attn_k_norm`, oversized `q_dim` or `kv_cache_len`).
   - Malformed BPE vocabulary/merge tables attempting unbounded token expansion or invalid token IDs (`id >= vocab_size`).
   - Pathological weights or numerical corner cases producing non-finite (`NaN` / `±Inf`) logits.
2. **Arbitrary Prompt Bytes**:
   - Any byte sequence (invalid UTF-8, embedded NULs, special ChatML delimiters, long inputs exceeding `max_seq_len`).

## 3. Verification Matrix: Machine-Proved vs. Algorithmic Design vs. Tested

Machine proofs cover the `#![total]` core library (`rattle_llm`) and assembly micro-kernel crates (`//kernels/v3`, opt-in `//kernels/avx512`) and their contracts; CLI orchestration (`src/cli.rt`, `src/main.rt`, `src/main_avx512.rt`), backend dispatch (`src/backend_v3.rt`, `src/backend_avx512.rt`), cross-thread dispatch, `pread64` I/O, outer batched-prefill & MoE expert-grouping buffer slicing, and partitioned argmax reduction (`src/pool.rt`) form a tested trusted execution shell (zero `unsafe`).

| Property | Assurance Level | Mechanism & Scope |
| --- | --- | --- |
| Zero `unsafe` blocks, zero proof escapes (`proved = False`, `unproved`, `axioms`), zero `.unproved`/`.axioms` artifacts | **Machine-checked (AnTT + CI)** | `#![total]` library crate attribute + CI static audit + `bazel-bin/` artifact audit |
| GGUF header/KV/tensor bounds, alignment, per-row block alignment (`tensor_row_aligned_v2`), and frozen budget checks (`4,096` tensors, `4,096` KV, `1 MiB` strings, `1,048,576` array elements, `64 GiB` file under `V3_MAX_FILE_BYTES`) | **Machine-proved (AnTT)** | `src/gguf.rt` (`check_array_len`, `read_string_span`, `compute_tensor_byte_size`, `parse_gguf`, `parse_gguf_header`) + `proofs/Gguf.antt` against `specs/LlmSpec.antt` + `specs/V2Spec.antt` + `specs/V3Spec.antt`. Note: `parse_gguf_header` proves span safety relative to its `total_file_len` parameter; actual disk length and read consistency belong to the I/O shell |
| Strict GGUF known-key type checking (`expected_known_kv_type`, including `qwen3moe.*`) & fail-closed model/tokenizer compatibility (`general.architecture ∈ {"qwen2", "qwen3", "qwen3moe"}`, explicit `key_length`/`value_length` consistency, Qwen3/Qwen3-MoE `attn_q_norm`/`attn_k_norm`, `tokenizer.ggml.model == "gpt2"`, `tokenizer.ggml.pre == "qwen2"`) | **Enforced in `#![total]` code + tested** | `expected_known_kv_type` (`src/gguf.rt`), `Qwen2Config::from_gguf` (`src/model.rt`), `Qwen2Tokenizer::from_gguf` (`src/tokenizer.rt`), conformance & CLI regression tests (`tests/src/lib.rt`, `tests/verify_cli_regressions.py`) |
| IEEE-754 `f16 -> f32` bit-pattern exactness & 65,536-entry LUT entrywise equality | **Machine-proved (AnTT)** | `f16_bits_to_f32_bits` proved equal to `specs.f16_to_f32_bits`; `build_f16_lut` proved length `65,536` and `lut[k] == to_f32(specs.f16_to_f32_bits k)` (`proofs/OpsFast.antt`) |
| `Q8_0` / `Q4_K` / `Q6_K` / `F16` / `F32` row/block bounds, batched-prefill kernel indexing (`batch_slice_start`), and `Q8_0` scalar block dot non-overflow (`[-524,288, +524,288]`) | **Machine-proved (AnTT)** | `src/quant.rt`, `src/quant_k.rt`, `src/ops_fast.rt` + `proofs/{Quant,OpsFast,Invariants}.antt` against `specs/{LlmSpec,V2Spec}.antt` |
| Qwen3-MoE 3D expert slice addressing (`SpecExpertSliceInBounds`) & Top-K router bounds (`ValidTopKSelection`) | **Machine-proved (AnTT)** | `src/model.rt` (`Tensor3DRef::checked_expert_slice`), `src/ops.rt` (`moe_router_topk_softmax`) + `proofs/{Model,Ops,SpecTheorems}.antt` against `specs/V3Spec.antt` |
| Portable `x86-64-v3` (7 AVX2 `asm fn` + 7 scaling drivers) & opt-in `AVX-512 VNNI` (6 `vpdpbusd` `asm fn` + 6 scaling drivers) micro-kernels (`mod 2^32` integer dot exactness) + zero-bounds-check `#![total]` scaling drivers | **Machine-proved (AnTT)** | `kernels/v3/` (`x86-64-v3`, `0` AVX-512 insns) and `kernels/avx512/` (`x86-64-v4+vbmi2+vnni+vpopcntdq`, `21` `vpdpbusd` insns) + `tests/src/{lib,avx512_test}.rt` |
| Bounded deterministic sampler (`sample_token_verified` `idx < logits.len()`, SplitMix64 PRNG, fail-closed invalid params & non-finite logits) & incremental UTF-8 stream decoder (`Utf8StreamDecoder`) | **Bounds & termination machine-proved (AnTT); float/CLI semantics tested** | `src/sample.rt` + `specs/V3Spec.antt` (`ValidSampledToken`) + `proofs/Invariants.antt` + `tests/src/lib.rt` + `tests/verify_cli_regressions.py` |
| SIMD integer dot kernels (`dot_q8_block_i16_simd`, `dot_q4_k_q8_0_simd`, `dot_q6_k_q8_0_simd`) memory safety & termination | **Machine-proved (AnTT)** | `#![total]` slice/index/termination proofs in `src/ops_fast.rt` and `src/quant_k.rt` |
| SIMD integer dot non-wraparound & numerical exactness vs. scalar references | **Algorithmic range design + conformance tested** | `Q8_0` (`[-16,256, +16,384]`), `Q4_K` (`[-1,920, +1,905]`), and `Q6_K` (`[-4,064, +4,096]`) products stay strictly inside `i16` before widening to `i32` (Rattle `Simd` integer ops are wrapping in semantics); verified on extreme and mixed inputs in `tests/src/lib.rt` |
| `ValidQwenConfig` (decoupled `q_dim = n_heads * head_dim`, Qwen2 & Qwen3), bound tensor shapes/types/spans, `kv_offset < kv_cache_len` | **Machine-proved (AnTT)** | `src/model.rt` + `proofs/Model.antt` + `SpecTheorems.kv_offset_in_bounds` against `specs/V2Spec.antt` |
| Tokenizer emitted `id < vocab_size` and bounded expansion (`encode(text).len() <= text.len()`) | **Machine-proved (AnTT)** | `src/tokenizer.rt` (`ValidTokenSeq` + length upper-bound postconditions) + `proofs/Tokenizer.antt` |
| Zero OOB, zero scalar integer overflow, `argmax < vocab_size`, `argmax_finite` fail-closed non-finite logit rejection | **Machine-proved bounds (AnTT) + tested** | `src/ops.rt` (`argmax`, `argmax_finite`, `is_finite_f32`), `src/forward.rt`, `src/ops_fast.rt`; unified across `--ref`, single-threaded, partitioned multi-threaded, `--dump-logits`, and `--stream` paths |
| `#![total]` library termination & library-internal `std::thread::join` GEMV data-race / deadlock freedom | **Machine-proved (AnTT, conditional)** | Applies to `#![total]` library code in `src/ops_fast.rt` (`std::thread::join` over disjoint `split_at`/`split_at_mut` slices + `exit_limit 0 + depth <= lock_limit`), assuming fair thread scheduling, responsive Linux syscalls, and sufficient OS resources. Does **not** cover the persistent CLI worker pool (`src/pool.rt`) |
| Persistent CLI worker pool (`src/pool.rt`), outer batched-prefill buffer slicing, `pread64` I/O, and CLI orchestration (`src/main.rt`) | **Tested execution shell (`#![dialect(Rust)]`, zero `unsafe`)** | Dispatches row partitions into `#![total]` `rattle_llm` kernels; covered by unit, synthetic-fixture, fault-injection, and real-model integration tests |
| Malformed GGUF bomb rejection under `320 MiB RLIMIT_AS` | **Empirically tested** | `tests/verify_m1_real.py` + `rattle_llm_cli inspect` under `ulimit -v 327680` |
| Bit-exact fast-path determinism (1T/MT/batch/`--no-batch-prefill`/`--stream` & `v3` vs `avx512`), bounded numerical tolerance vs. `--ref` (f32 activations) & documented real-model greedy token agreement vs. NumPy / C11 / `llama.cpp` | **Empirically tested (tiered, fail-closed; NOT universal `--ref` bit-exactness)** | `tests/verify_cli_regressions.py` + `tests/verify_m2_ref.py` + `bench/run.sh` (strict default) + `bench/validate_results.py` + `bench/test_gate.sh` + Qwen3-1.7B / Coder-3B / Qwen3-30B-A3B verification |

## 4. Trusted Computing Base (TCB)

Aligned with Rattle 0.2.0's own threat model (`rattle/docs/THREAT_MODEL.md`), trusting a verified `rattle_llm_cli` binary requires trusting:

### Toolchain & Build TCB (Rattle 0.2.0 / AnTT)
1. **AnTT (Kernel, Elaborator, Cache, and Interface)** — AnTT's proof-checking kernel, elaborator, cache handling, and Rattle's interface to AnTT.
2. **Rattle Front End** — Source-to-MIR lowering and contract parsing (proofs are checked on MIR, so a front-end lowering bug could verify a different program or statement than intended).
3. **Semantic Definitions & Standard Library Contracts** — The semantics of MIR, program logic definitions, backend refinement theorem statement, and standard library contracts (which rule out heap overflows, use-after-free, and double frees).
4. **Machine Model** — Rattle's models of the `x86-64-v3` processor and Linux (`6.18` kernel behavior assumptions), assumed equivalent between the tested Lean model and the AnTT model.
5. **Rattle Driver & Executable Bootstrap (Not LLVM)** — The driver that invokes AnTT, acts on its verdict, and writes the executable, plus Rattle's own verified x86-64-v3 backend **bootstrap** (not LLVM) and the linked AnTT/musl libraries inside the `rattle` executable.
6. **Build System & Caches** — Bazel, Rattle's Bazel rules, their caches, and SHA-256 integrity.

*Explicitly NOT in the TCB*: Rattle's **borrow checker** and **proof generator** are not trusted components because AnTT independently verifies their output.

### Project & Runtime TCB (`rattle-llm`)
7. **Mathematical Specifications (`specs/LlmSpec.antt`, `specs/V2Spec.antt`, `specs/V3Spec.antt`, `kernels/*/specs/`)** —
   - Frozen v0.1 spec `specs/LlmSpec.antt`: SHA-256 `019b34d0ee7e42fa38b15b0f7d0910079c6bf89ad6a7c366adadf91febaf3290`
   - Frozen v0.2 spec `specs/V2Spec.antt`: SHA-256 `7f8fa1c1b95275cb7dd66e38944c664cfeb9df155b331d1c8861873853653448`
   - v0.3 spec extension `specs/V3Spec.antt`: SHA-256 `f1c05eeb04ff2c7cb72fe91c9ed04319ab7338921d7b0af4634b087cafeccc5a`
   - Plus `kernels/v3/specs/` (portable `x86-64-v3`) and opt-in `kernels/avx512/specs/` (`x86-64-v4+vbmi2+vnni+vpopcntdq`), and library function contracts reviewed alongside them.
8. **`#![dialect(Rust)]` CLI & Worker-Pool Execution Shell (`src/cli.rt`, `src/main.rt`, `src/main_avx512.rt`, `src/pool.rt`, `src/backend_v3.rt`, `src/backend_avx512.rt`)** — Zero `unsafe`, outside `#![total]` (3,008 LOC combined across both CLI backends). Handles `argv` parsing, `fs::metadata` file-length checks, `pread64` (`FileExt::read_exact_at`) header/in-RAM/streaming I/O, persistent thread-pool synchronization (`RwLock`, per-worker `Mutex`, atomic `epoch`/`done` barrier), outer batched-prefill buffer management and slicing, partitioned argmax reduction with non-finite detection, and `stdout`/`stderr` output.
9. **Operating System, Hardware & Model Weights** — Linux kernel syscalls (`mmap`, `clone`, `futex`, `pread64`, `read`, `write`), `x86-64-v3` CPU execution under Rattle's machine-model assumptions (no attached debugger, no external memory modification, no blocked runtime syscalls via seccomp, standard fds 0/1/2 open), and external integrity of the `.gguf` model file.

## 5. Known Limitations & Resource-Exhaustion Caveats

- **OS Allocation, Stack Overflow & Thread-Creation Exhaustion**: `#![total]` proves absence of panics, scalar arithmetic overflow, OOB accesses, deadlocks, and infinite loops in the core library under fair scheduling, responsive runtime syscalls, and sufficient host resources. As documented in Rattle 0.2.0's threat model, a verified executable can still abort cleanly if it runs out of stack, heap (`Vec::with_capacity` for a large model or KV-cache), or OS thread quota (`RLIMIT_AS` / `RLIMIT_NPROC`), and the backend theorem permits stack overflow at any call.
- **No Panic Recovery in Worker Pool**: Per Rattle 0.2.0 (`docs/REFERENCE.md`), panics abort the process rather than unwinding stacks. The persistent worker pool (`src/pool.rt`) handles operational errors (`pread64` failures, non-finite logits, shape errors) via explicit `Result` propagation without hanging, and is **not** claimed to provide Rust-style unwinding panic recovery.
- **File Loading & Memory Complexity (`pread64` vs. `mmap`)**: Rattle 0.2.0 `os::linux` does not expose `mmap(2)`, so `rattle_llm_cli` uses zero-`unsafe` `FileExt::read_exact_at` (`pread64`) after checking `meta.len() <= V3_MAX_FILE_BYTES (64 GiB)`:
  - `inspect` reads only the header prefix (`O(header_bytes)` RAM).
  - Default in-RAM `generate`/`bench` allocates a single `Vec<u8>` of exact file size and loads chunks in parallel via `pread64` (eliminating `fs::read`'s 2× reallocation peak; memory proportional to file size plus KV-cache and scratch).
  - `--stream` reads each tensor on demand into a reusable buffer, with peak memory `O(max_tensor_bytes + KV_cache + batch_scratch + tokenizer_state)` rather than full model file size.
  - Because `parse_gguf_header` trusts the `total_file_len` passed by the I/O shell, concurrent external truncation or short reads are reported at runtime when `read_exact_at` returns an I/O error rather than prevented by the header proof. Same-length in-place file mutations are not guaranteed to trigger a `pread64` I/O error, and successful reads do not guarantee cross-layer snapshot consistency; keeping the `.gguf` model file immutable during loading and streaming inference is an operational precondition.
- **CI Self-Hosted Runner Trust Boundary**: `.github/workflows/ci.yml` restricts self-hosted `build-and-prove` runs to trusted `push` (`main`) and `workflow_dispatch` events (never untrusted `pull_request` events) and requires an isolated, ephemeral runner before enabling `vars.RATTLE_TOOLCHAIN_AVAILABLE`.
- **No Side-Channel / Constant-Time Claims**: `rattle-llm` is a CPU inference engine and makes no constant-time or microarchitectural side-channel guarantees (e.g., `f16_lut` performs data-dependent cache lookups).
- **No Cryptographic Model Signing**: `rattle-llm` verifies structural GGUF safety, budgets, and Qwen2/Qwen3/GPT-2 metadata compatibility, not cryptographic provenance of model weights; verify model SHA-256 externally before running untrusted weights.

## 6. v0.3 Shell Boundary Summary (`src/pool.rt`, `src/cli.rt`, `src/backend_*.rt`)

- **Persistent Spin-Barrier Worker Pool (`src/pool.rt`, `#![dialect(Rust)]`, zero `unsafe`)**: Uses `std::thread::scope`, `RwLock`, per-worker `Mutex` slots, and an atomic `epoch`/`done` spin-barrier (with `thread::yield_now()` fallback) to dispatch disjoint row ranges into the `#![total]` proved `rattle_llm` library kernels (`matmul_tensor_slice_rows_preq`, `batch_matmul_tensor_slice_rows_preq`). Thread-pool liveness depends on OS thread scheduling fairness and sits outside the `#![total]` termination boundary; kernel-level tensor bounds, quantization unpacking, and inner batch-slice addressing (`batch_slice_start`) are machine-proved inside `#![total]` `rattle_llm`, while outer batch buffer allocation/slicing, `pread64` I/O, and synchronization are verified by testing.

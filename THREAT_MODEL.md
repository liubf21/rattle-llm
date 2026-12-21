# Threat Model & Trusted Computing Base (TCB)

## 1. Security Goals

`rattle-llm` is designed to parse and execute untrusted **GGUF v3** model files and untrusted user prompt bytes without memory corruption, undefined behavior, out-of-bounds tensor/KV-cache reads or writes, scalar integer overflow, incompatible-architecture confusion, or attacker-controlled pre-allocation memory bombs.

## 2. Adversary Model

We consider an adversary who can supply:
1. **Arbitrary / Malicious GGUF Files** (passed to `inspect_model_bytes`, `parse_gguf`, `Qwen2Engine::from_gguf_bytes`, or `rattle_llm_cli inspect/generate/bench`), including:
   - Truncated headers, truncated KV arrays, or truncated tensor tables.
   - Inflated `tensor_count` (`> 4,096`), `kv_count` (`> 4,096`), nested array lengths (`> 1,048,576`), or string lengths (`> 1,048,576` bytes) attempting gigabyte allocations from a tiny file.
   - Overflowing tensor dimensions (`dims[0] * dims[1] * ...`), misaligned or out-of-bounds tensor `rel_offset`, or unsupported `ggml_type` values.
   - Incompatible model or tokenizer metadata (`general.architecture != "qwen2"`, `tokenizer.ggml.model != "gpt2"`, `tokenizer.ggml.pre != "qwen2"`).
   - Malformed Qwen2 architecture hyperparameters (`n_heads = 0`, `n_kv_heads = 0`, `n_heads % n_kv_heads != 0`, odd `head_dim`, oversized `kv_cache_len`).
   - Malformed BPE vocabulary/merge tables attempting unbounded token expansion or invalid token IDs (`id >= vocab_size`).
2. **Arbitrary Prompt Bytes**:
   - Any byte sequence (invalid UTF-8, embedded NULs, special ChatML delimiters, long inputs exceeding `max_seq_len`).

## 3. Verification Matrix: Machine-Proved vs. Algorithmic Design vs. Tested

| Property | Assurance Level | Mechanism & Scope |
| --- | --- | --- |
| Zero `unsafe` blocks, zero proof escapes (`proved = False`, `unproved`, `axioms`), zero `.unproved`/`.axioms` artifacts | **Machine-checked (AnTT + CI)** | `#![total]` crate attribute + CI static audit + `bazel-bin/` artifact audit |
| GGUF header/KV/tensor bounds, alignment, and frozen budget checks (`4,096` tensors, `4,096` KV, `1 MiB` strings, `1,048,576` array elements, `16 GiB` file) | **Machine-proved (AnTT)** | `src/gguf.rt` (`check_array_len`, `read_string_span`, `parse_gguf`) + `proofs/Gguf.antt` against frozen `specs/LlmSpec.antt` + hardcoded literal tests |
| Fail-closed model & tokenizer compatibility (`general.architecture == "qwen2"`, `tokenizer.ggml.model == "gpt2"`, `tokenizer.ggml.pre == "qwen2"`) | **Enforced in `#![total]` code + tested** | `Qwen2Config::from_gguf` (`src/model.rt`), `Qwen2Tokenizer::from_gguf` (`src/tokenizer.rt`), conformance tests (`tests/src/lib.rt`) |
| IEEE-754 `f16 -> f32` bit-pattern exactness & 65,536-entry LUT entrywise equality | **Machine-proved (AnTT)** | `f16_bits_to_f32_bits` proved equal to `specs.f16_to_f32_bits`; `build_f16_lut` proved length `65,536` and `lut[k] == to_f32(specs.f16_to_f32_bits k)` (`proofs/OpsFast.antt`) |
| `Q8_0` row/block bounds & scalar block integer dot non-overflow (`[-524,288, +524,288]`) | **Machine-proved (AnTT)** | `src/quant.rt` + `dot_q8_block_i32_ref` (`src/ops_fast.rt`) + `proofs/{Quant,OpsFast}.antt` |
| SIMD block integer dot (`dot_q8_block_i16_simd`) memory safety & termination | **Machine-proved (AnTT)** | `#![total]` slice/index/termination proof in `src/ops_fast.rt` |
| SIMD block integer dot (`dot_q8_block_i16_simd`) non-wraparound & exact equality to `dot_q8_block_i32_ref` | **Algorithmic design + conformance tested** | `u8→i8` × `i8` products in `[-16,256, +16,384]` widened to `i32` before summation (Rattle `Simd` integer ops are wrapping in semantics); verified on extreme `-128 × -128 = +524,288` and mixed inputs in `tests/src/lib.rt` |
| `ValidQwen2Config`, bound tensor shapes/types/spans, `kv_offset < kv_cache_len` | **Machine-proved (AnTT)** | `src/model.rt` + `proofs/Model.antt` + `SpecTheorems.kv_offset_in_bounds` |
| Tokenizer emitted `id < vocab_size` and bounded expansion (`encode(text).len() <= text.len()`) | **Machine-proved (AnTT)** | `src/tokenizer.rt` (`ValidTokenSeq` + length upper-bound postconditions) + `proofs/Tokenizer.antt` |
| Zero OOB, zero scalar integer overflow, `argmax < vocab_size`, `forward_token[_fast] < vocab_size` | **Machine-proved (AnTT)** | `src/ops.rt`, `src/forward.rt`, `src/ops_fast.rt` |
| `#![total]` termination & multi-threaded GEMV data-race / deadlock freedom | **Machine-proved (AnTT, conditional)** | `#![total]` `std::thread::join` over disjoint `split_at`/`split_at_mut` slices + `exit_limit 0 + depth <= lock_limit`; holds for `#![total]` library code assuming fair thread scheduling, responsive Linux kernel/runtime syscalls, and sufficient OS resources |
| Malformed GGUF bomb rejection under `320 MiB RLIMIT_AS` | **Empirically tested** | `tests/verify_m1_real.py` + `rattle_llm_cli inspect` under `ulimit -v 327680` |
| Numerical closeness, tested `t=1/8/16` repeatability & 16/16 greedy token agreement vs. NumPy / C11 / `llama.cpp` | **Empirically tested (fail-closed)** | `tests/verify_m2_ref.py` + `bench/run.sh --require-llama-cpp` + `bench/validate_results.py` + `bench/test_gate.sh` |
| CLI argument parsing, file I/O, stdout streaming | **Tested (`#![dialect(Rust)]`, zero `unsafe`)** | `src/main.rt` delegates all model/inference logic to `#![total]` `rattle_llm` |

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
7. **Frozen Mathematical Specification (`specs/LlmSpec.antt`)** — Frozen SHA-256 `019b34d0ee7e42fa38b15b0f7d0910079c6bf89ad6a7c366adadf91febaf3290`, plus library function contracts reviewed alongside it.
8. **Thin `#![dialect(Rust)]` CLI Entrypoint (`src/main.rt`)** — Handles `argv`, `fs::metadata`/`fs::read`, and `stdout`/`stderr` I/O (zero `unsafe`; outside `#![total]`).
9. **Operating System, Hardware & Model Weights** — Linux kernel syscalls (`mmap`, `clone`, `futex`, `read`, `write`), `x86-64-v3` CPU execution under Rattle's machine-model assumptions (no attached debugger, no external memory modification, no blocked runtime syscalls via seccomp, standard fds 0/1/2 open), and external integrity of the `.gguf` model file.

## 5. Known Limitations & Resource-Exhaustion Caveats

- **OS Allocation, Stack Overflow & Thread-Creation Exhaustion**: `#![total]` proves absence of panics, scalar arithmetic overflow, OOB accesses, deadlocks, and infinite loops under fair scheduling, responsive runtime syscalls, and sufficient host resources. As documented in Rattle 0.2.0's threat model, a verified executable can still abort cleanly if it runs out of stack, heap (`Vec::with_capacity` for a valid 675 MB model or valid KV-cache), or OS thread quota (`RLIMIT_AS` / `RLIMIT_NPROC`), and the backend theorem permits stack overflow at any call.
- **File Loading**: `rattle_llm_cli` enforces `meta.len() <= DEFAULT_MAX_FILE_BYTES` before calling `fs::read`, so valid large models require virtual memory proportional to file size plus KV-cache. Streaming/mmap loading is out of scope for v0.1.
- **CI Self-Hosted Runner Trust Boundary**: `.github/workflows/ci.yml` restricts self-hosted `build-and-prove` runs to trusted `push` (`main`) and `workflow_dispatch` events (never untrusted `pull_request` events) and requires an isolated, ephemeral runner before enabling `vars.RATTLE_TOOLCHAIN_AVAILABLE`.
- **No Side-Channel / Constant-Time Claims**: `rattle-llm` is a CPU inference engine and makes no constant-time or microarchitectural side-channel guarantees (e.g., `f16_lut` performs data-dependent cache lookups).
- **No Cryptographic Model Signing**: `rattle-llm` verifies structural GGUF safety, budgets, and Qwen2/GPT-2 metadata compatibility, not cryptographic provenance of model weights; verify model SHA-256 externally before running untrusted weights.

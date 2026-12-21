# rattle-llm

A machine-verified **Qwen2.5 CPU inference engine** written in [Rattle](https://rattle-lang.org) 0.2.0 and formally verified in **AnTT** (`#![total]`, zero `unsafe`, zero proof escapes), shipping as a **485.8 KiB (`497,440` bytes) static-PIE x86-64 Linux executable** with zero external runtime dependencies.

It parses untrusted GGUF v3 model files with overflow-safe budget guards, validates model/tokenizer compatibility fail-closed, embeds a proved byte-level Qwen2 BPE tokenizer, executes Q8_0 / F16 / F32 Qwen2 Transformer layers with AVX2 SIMD and `#![total]` structured multi-threading, and runs real **Qwen2.5-0.5B-Instruct (Q8_0)** inference cross-verified token-for-token against both a native C11 OpenMP baseline and upstream `llama.cpp`.

---

## Verification Boundary: What Is Proved vs. Designed/Measured vs. Tested

We strictly separate machine-checked AnTT theorems from algorithmic design properties, empirical measurements, and tests.

### 1. Machine-Proved in AnTT (`#![total]`, zero `unsafe`, zero `.unproved` / `.axioms`)
Every core library module under `src/` (except the thin CLI entrypoint `src/main.rt`) is compiled under `#![total]` with all proof obligations discharged against the frozen specification [`specs/LlmSpec.antt`](specs/LlmSpec.antt) (SHA-256 `019b34d0ee7e42fa38b15b0f7d0910079c6bf89ad6a7c366adadf91febaf3290`):

- **Safe GGUF v3 Binary Parser (`src/gguf.rt`, `proofs/Gguf.antt`)**:
  - Rejects malformed, truncated, overflowing, or over-budget files before allocating tensor/KV/string/array structures against frozen spec budgets (`DEFAULT_MAX_TENSORS = 4,096`, `DEFAULT_MAX_KV = 4,096`, `DEFAULT_MAX_STRING_BYTES = 1 MiB` (`1,048,576` bytes), `DEFAULT_MAX_ARRAY_LEN = 1,048,576`, `DEFAULT_MAX_FILE_BYTES = 16 GiB`).
  - Proves `ValidGgufLayout`, `ValidTensorSpan`, and `check_array_len` / `read_string_span` budget bounds directly against `specs/LlmSpec.antt`: every returned `GgufTensorMeta` has an overflow-free, alignment-checked byte span strictly within `[data_offset, file_len]`.
- **Quantization & IEEE-754 Float Conversion (`src/quant.rt`, `proofs/Quant.antt`, `src/ops_fast.rt`, `proofs/OpsFast.antt`)**:
  - `f16_bits_to_f32_bits` is machine-proved identical to `specs.f16_to_f32_bits` across all 65,536 IEEE-754 binary16 bit patterns (normals, subnormals, ±0, ±Inf, NaN).
  - `build_f16_lut` is machine-proved to have length `65,536` **and** entrywise equality `lut[k] == to_f32(specs.f16_to_f32_bits k)` for every `k < 65,536`.
  - Proved overflow-free `Q8_0` row/block indexing (`34` bytes per `32`-element block), `F16`/`F32` little-endian slice decoding, and scalar `dot_q8_block_i32_ref` bounded in `[-524,288, +524,288]` (zero `i32` overflow).
- **Embedded Qwen2 GGUF-BPE Tokenizer (`src/tokenizer.rt`, `proofs/Tokenizer.antt`)**:
  - Fail-closed validation of `tokenizer.ggml.model == "gpt2"` and `tokenizer.ggml.pre == "qwen2"` before loading vocabulary and merge ranks.
  - Proves `ValidTokenId(id, vocab_size)` (`id < vocab_size`) for every emitted token, bounded expansion `encode(text).len() <= text.len()`, and panic-free byte decoding.
- **Qwen2 Model Binding & KV-Cache (`src/model.rt`, `proofs/Model.antt`)**:
  - Fail-closed validation of `general.architecture == "qwen2"` and `specs.ValidQwen2Config` (`dim = n_heads * head_dim`, `n_kv_heads | n_heads`, `2 | head_dim`, positive dimensions, bounded KV-cache size).
  - Proves exact tensor shapes, storage types (`F32`/`F16`/`Q8_0`), and file-span bounds for all layer weights/biases and tied/untied output head.
  - Proves `kv_offset(layer, pos, kv_head, d) < kv_cache_len` (`SpecTheorems.kv_offset_in_bounds`) for every KV-cache read, write, and contiguous head slice.
- **Transformer Operators, Forward Pass & AVX2/Multi-Threaded Fast Path (`src/ops.rt`, `src/forward.rt`, `src/ops_fast.rt`, `proofs/{Ops,Forward,OpsFast}.antt`)**:
  - Proves memory/index safety (zero OOB accesses), zero scalar integer overflow/division-by-zero, `argmax < logits.len()`, and `forward_token[_fast] < cfg.vocab_size`.
  - Proves `#![total]` termination and multi-threaded row-parallel GEMV data-race freedom & deadlock freedom (`std::thread::join` over disjoint `split_at`/`split_at_mut` slices + `exit_limit 0 + depth <= lock_limit`) for `#![total]` library code, conditioned on fair thread scheduling, responsive Linux runtime syscalls, and sufficient OS resources (see [`THREAT_MODEL.md`](THREAT_MODEL.md)).
  - Zero-precondition `inspect_model_bytes` and `Qwen2Engine` encapsulate all cross-structure invariants for safe callers.

### 2. Algorithmic Design & Measured Properties (Not Machine-Proved in AnTT)
- **SIMD integer exactness & non-wraparound (`dot_q8_block_i16_simd`)**: Rattle 0.2.0's `Simd` integer operations use wrapping semantics, so AnTT proves memory safety, zero-OOB, and termination of `dot_q8_block_i16_simd`, not arithmetic equivalence to `dot_q8_block_i32_ref`. Overflow-freedom and exactness for all valid `(w_q: &[u8], x_q: &[i8])` inputs follow from **algorithmic range design** (each `i8 × i8` product lies in `[-16,256, +16,384]`, strictly within `i16`, and products are widened to `i32` before any addition) and are **verified by conformance tests** (including the extreme all-`-128 × -128 = +524,288` case).
- **Floating-point numerical closeness & multi-thread repeatability**: Numerical closeness across `rattle_llm_fast` (Q8_0×Q8_0), `rattle_llm_ref` (Q8_0×F32), native C11, and `llama.cpp` is empirically cross-verified (reassociated IEEE-754 reductions and activation quantization introduce small finite rounding differences). On the tested benchmark prompts and synthetic matvec tests, `rattle_llm_fast` produces identical greedy token sequences and identical printed step-0 top logits across `t=1, 8, 16` threads; this is an empirical property of the tested inputs rather than a machine-proved universal bit-equality theorem for all logits on arbitrary inputs.
- **Inference throughput, SIMD instruction selection, and thread scaling** are empirical measurements, not formal complexity proofs.
- **OS resource exhaustion** (stack overflow, heap OOM, or `clone()`/`mmap` failure under tight `RLIMIT_AS`/`RLIMIT_NPROC`) is outside `#![total]` proofs (see [`THREAT_MODEL.md`](THREAT_MODEL.md)).

### 3. Tested (`#![dialect(Rust)]`, Outside `#![total]` Proof Boundary)
- Thin static-PIE CLI wrapper (`src/main.rt`, zero `unsafe`, delegates all parsing/validation/inference to `#![total]` `rattle_llm`).
- Conformance test suite (`tests/src/lib.rt`: GGUF independent literal budgets, fail-closed model/tokenizer compatibility, quantization, tokenizer, M2 reference ops, M3 SIMD `-128 × -128` exactness, f16 LUT checks, and multi-thread matvec repeatability).
- End-to-end real-model verification (`tests/verify_m1_real.py`, `tests/verify_m2_ref.py`) and fail-closed benchmark suite (`bench/`).

---

## Real Qwen2.5-0.5B-Instruct Output & Benchmarks

Tested on official **`Qwen2.5-0.5B-Instruct-Q8_0`** (`qwen2.5-0.5b-instruct-q8_0.gguf`, `675,710,816` bytes, 24 layers, `dim=896`, `inter=4864`, 14 Q heads / 2 KV heads, `vocab=151,936`, SHA-256 `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e`) on Intel Xeon Platinum 8582C (x86-64, 64 vCPU, Linux):

### Qualitative ChatML Output (`rattle_llm_cli generate --chat`)
- **English** (`"What is 2+2? Answer in one sentence."`):
  > `2+2 equals 4.`
  (7/7 greedy token match with M2 reference, NumPy reference, native C11, and `llama.cpp`.)
- **Chinese** (`"用一句话介绍什么是形式化验证。"`):
  > Reference (`--ref`): `形式化验证是一种通过数学和逻辑方法来验证软件或系统功能和性能的验证方法。` (21/21 exact match with NumPy reference, max step-0 logit diff `6.10e-06`)
  > Fast (`Q8_0×Q8_0`): `形式化验证是一种基于数学和逻辑的验证方法，用于验证软件或系统的设计、实现和运行是否符合预期的规范和标准。`

### Apples-to-Apples Benchmark (`bench/run.sh --require-llama-cpp`, 41 prompt tokens, 16 generated tokens)

| Engine | Threads | Prefill (tok/s) | Decode (tok/s) | Binary / Lib Size | Step-0 Top (ID / Logit) | Greedy Token Match |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `rattle_llm_ref` (M2 scalar `#![total]`) | 1 | 5.31 | 3.90 | **485.8 KiB** (static-PIE) | `17` (24.6081) | 16/16 (reference) |
| `rattle_llm_fast` (AVX2 `#![total]`) | 1 | **16.53** | **12.18** | **485.8 KiB** (static-PIE) | `17` (24.3617) | **16/16 exact** |
| `rattle_llm_fast` (AVX2 + `thread::join`) | 8 | 16.68 | 15.60 | **485.8 KiB** (static-PIE) | `17` (24.3617) | **16/16 exact** |
| `rattle_llm_fast` (AVX2 + `thread::join`) | 16 | **20.75** | **18.54** | **485.8 KiB** (static-PIE) | `17` (24.3617) | **16/16 exact** |
| `c_q8` (`gcc -O3 -march=native -fopenmp`) | 1 | 15.15 | 11.40 | 37.6 KiB (+glibc/libgomp) | `17` (24.5639) | **16/16 exact** |
| `c_q8` (`gcc -O3 -march=native -fopenmp`) | 8 | 90.03 | 69.05 | 37.6 KiB (+glibc/libgomp) | `17` (24.5639) | **16/16 exact** |
| `c_q8` (`gcc -O3 -march=native -fopenmp`) | 16 | 145.27 | 108.13 | 37.6 KiB (+glibc/libgomp) | `17` (24.5639) | **16/16 exact** |
| `llama_cpp` (`0.3.16`, `-DGGML_NATIVE=ON`) | 1 | 307.61 | 36.28 | 4,603.8 KiB (shared libs) | `17` (24.5261) | **16/16 exact** |
| `llama_cpp` (`0.3.16`, `-DGGML_NATIVE=ON`) | 8 | 926.75 | 129.52 | 4,603.8 KiB (shared libs) | `17` (24.5261) | **16/16 exact** |
| `llama_cpp` (`0.3.16`, `-DGGML_NATIVE=ON`) | 16 | 1,193.83 | 240.44 | 4,603.8 KiB (shared libs) | `17` (24.5261) | **16/16 exact** |

**Key Engineering Takeaways (Honest Analysis):**
1. **Single-thread win over `-O3 -march=native` C**: On 1 core, `rattle_llm_fast` (**16.53 / 12.18 tok/s**) beats our native C11 baseline (**15.15 / 11.40 tok/s**) by **+9.1% prefill / +6.8% decode** and is **3.1× faster** than M2 scalar, using proof-erased bounds checks, overflow-free `i8 × i8 → i16 → i32` AVX2 SIMD dot products, and the machine-proved 65,536-entry `f16` LUT.
2. **Why multi-thread scaling saturates around ~18.5 tok/s vs. OpenMP / `llama.cpp`**: To keep the entire inference kernel **100% `#![total]`** with machine-proved deadlock-freedom and termination, `rattle-llm` uses Rattle's total structured `std::thread::join` rather than a persistent partial worker thread pool. Spawning/joining OS threads per GEMV amortizes on the `151,936 × 896` LM head, but pays Linux `clone()`/`munmap()` latency on smaller 0.65 ms FFN projections where OpenMP and `llama.cpp` reuse persistent spin/futex workers.
3. **Why `llama.cpp` prefill & decode are faster**: `llama.cpp` batches all 41 prompt tokens into a single GEMM (instead of sequential GEMV) and dispatches hand-written AVX-512 VNNI (`vpdpbusd`) assembly on Xeon 8582C, whereas Rattle 0.2.0 targets portable `x86-64-v3` (AVX2 + FMA).
4. **Compact static-PIE deployment**: `rattle_llm_cli` is **485.8 KiB (`497,440` bytes)** statically linked (zero `libc`/`libstdc++`/`libgomp` runtime dependencies) vs. **4.5 MiB** of shared libraries for `llama.cpp`. On the benchmarked prompt and tested matvec workloads, `rattle_llm_fast` produces identical greedy outputs and matching printed step-0 top logits across `t=1, 8, 16`.

---

## CLI Usage

```bash
# 1. Inspect and validate a GGUF model (exits non-zero on malformed/over-budget/incompatible files)
./bazel-bin/rattle_llm_cli inspect /path/to/qwen2.5-0.5b-instruct-q8_0.gguf

# 2. Run Qwen2.5 ChatML generation (fast AVX2 + multi-thread path)
./bazel-bin/rattle_llm_cli generate /path/to/qwen2.5-0.5b-instruct-q8_0.gguf \
  --prompt "What is 2+2? Answer in one sentence." --chat --max-tokens 32 --threads 16

# 3. Run M2 scalar reference forward pass for differential verification
./bazel-bin/rattle_llm_cli generate /path/to/qwen2.5-0.5b-instruct-q8_0.gguf \
  --prompt "What is 2+2? Answer in one sentence." --chat --max-tokens 32 --ref --dump-logits

# 4. Run built-in prefill/decode benchmark
./bazel-bin/rattle_llm_cli bench /path/to/qwen2.5-0.5b-instruct-q8_0.gguf \
  --prompt-tokens 32 --gen-tokens 32 --threads 16
```

---

## Trusted Computing Base (TCB) & Security

See [`THREAT_MODEL.md`](THREAT_MODEL.md) for the full adversary model, Rattle 0.2.0-aligned TCB inventory (AnTT kernel/elaborator/cache, front end, semantic definitions & stdlib contracts, x86-64-v3/Linux machine model, driver, Rattle's own x86-64-v3 bootstrap — **not LLVM**, and Bazel build caches; excluding the borrow checker and proof generator), resource-exhaustion caveats, and adversarial GGUF bomb mitigation (`320 MiB RLIMIT_AS`).

See [`REPRODUCE.md`](REPRODUCE.md) for step-by-step build, proof-check, model download, and strict 4-engine benchmark reproduction instructions.

## License

Apache-2.0 — see [`LICENSE`](LICENSE).

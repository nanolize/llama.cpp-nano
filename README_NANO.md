<p>
  <img src="https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg" alt="llama.cpp" width="420" />
</p>

# llama.cpp-nano

[![nanolized by nanolize](https://img.shields.io/badge/nanolized_by-nanolize-76B900?style=flat&labelColor=050607)](https://nvlabs.github.io/nanolize/)
[![Upstream](https://img.shields.io/badge/upstream-ggml--org%2Fllama.cpp%40115deee8-050607?style=flat&labelColor=16181B)](https://github.com/ggml-org/llama.cpp/tree/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d)
[![Source Tokens](https://img.shields.io/badge/source_tokens-%E2%88%9294.8%25-76B900?style=flat&labelColor=050607)](#2-size--scope-breakdown)
[![Behavior Checks](https://img.shields.io/badge/behavior_checks-104%2F104_pass-76B900?style=flat&labelColor=050607)](#3-verification--benchmarks)
[![License](https://img.shields.io/badge/license-MIT-4C7614?style=flat&labelColor=050607)](LICENSE)
[![Verification Demo](https://img.shields.io/badge/demo-verification_report-76B900?style=flat&labelColor=050607)](https://nvlabs.github.io/nanolize/results/llama-cpp/)

A [*nanolize*](https://nvlabs.github.io/nanolize/) rewrite of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp/tree/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d) at commit `115deee8` — keeping the core library for **x86 CPU and CUDA** and rewriting `src/` from scratch: **94.8% fewer source tokens** excluding files kept verbatim (**−28.7%** within the rewritten `src/` library files alone), passing all **104 / 104 frozen behavior checks** and all **9 / 9 performance criteria**.

> The original upstream README is preserved in [`README.md`](README.md). To inspect the exact rewrite diff against the upstream snapshot, run `git diff 6f2ec5a8 4e53c4c3` (the upstream snapshot and the rewrite, the first two commits of this repository).

---

## 1. Nanolization Summary

| Field | Value |
|---|---|
| **Upstream Repository** | [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) |
| **Base Commit** | [`115deee8ecfbbacb1ab8a6137b62aac1f2f0724d`](https://github.com/ggml-org/llama.cpp/tree/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d) (`115deee8`) |
| **License** | MIT License ([`LICENSE`](LICENSE)) |
| **Domain / Language** | LLM inference in C/C++ · C++ (C API via `include/llama.h`) |
| **Scope** | `selected` — x86 CPU & CUDA inference core retained (`src/` rewritten; `ggml` CPU/CUDA, model definitions, and `common/` kept verbatim; other backends, non-x86 architectures, tools, server, and web UI omitted) |
| **Source Size (excl. kept verbatim)** | `8,820,651 → 462,473` tokens (**−94.8%**, 5.24% retained; combines `src/` rewrite and feature selection) |
| **Rewritten `src/` Library Size** | `648,656 → 462,473` tokens (**−28.7%**, 71.30% retained) · `62,456 → 43,883` lines (**−29.7%**) · `64 → 63` files |
| **Kept Verbatim (source)** | `689` files · `255,259` lines · `3,437,360` tokens (byte-identical to upstream) |
| **Left Out of Edition (source)** | `1,609` files · `660,964` lines · `7,973,471` tokens |
| **Behavior Checks** | **104 / 104 passed** (`80` designed test & scenario files included under `tests/nanolize_contracts/`) |
| **Performance Criteria** | **9 / 9 passed** (`0.96×`–`1.82×` on CPU benchmarks vs upstream) |
| **Harness & Agent** | *nanolize* (`llama-claude7`, delivery `9128566d`) · Claude Fable 5.2 (`scope=selected`, `performance=on`) · `$437.60` · `4h 4min` |
| **Interactive Demo** | [nvlabs.github.io/nanolize/results/llama-cpp/](https://nvlabs.github.io/nanolize/results/llama-cpp/) |

---

## 2. Size & Scope Breakdown

Measured across source files (excluding tests; tiktoken `cl100k_base`):

| Category | Files (Orig → Nano) | Lines (Orig → Nano) | Tokens (Orig → Nano) | Token Change |
|---|---:|---:|---:|---:|
| **Rewritten library source (`src/`)** | 64 → 63 | 62,456 → 43,883 | 648,656 → 462,473 | **−28.7%** |
| **Left out of this edition** (unselected backends/tools/UI) | 1,609 → 0 | 660,964 → 0 | 7,973,471 → 0 | −100.0% |
| **Source excl. kept verbatim** (headline metric) | — | — | 8,820,651 → 462,473 | **−94.8%** |
| **Kept verbatim** (unchanged bytes) | 689 → 689 | 255,259 → 255,259 | 3,437,360 → 3,437,360 | 0.0% |

**What was rewritten (`src/`, `64 → 63` files):**
- Core library implementation files under `src/`: model loading/saving, KV caches & recurrent/hybrid memory, inference context & graph construction, vocabulary & SentencePiece/BPE tokenization, Unicode helpers, sampling chains, GBNF grammars, LoRA adapters, chat templates, quantization, and `src/llama.cpp`.

**What was kept verbatim (`689` source files, `3,437,360` tokens):**
- `ggml/` with its x86 CPU and CUDA backends, `src/models/` architecture definitions, `include/` public C headers (`llama.h`), `common/`, CMake build files, and vendored headers.

**What was left out (`1,609` source files, `7,973,471` tokens):**
- Non-x86 / non-CUDA backends (Metal, Vulkan, SYCL, ROCm/HIP, OpenCL, CANN, MUSA, WebGPU, etc.), CLI tools (`tools/cli`, `tools/server`, `tools/completion`), the web UI, Python conversion scripts (`conversion/`), and mobile/packaging wrappers.

---

## 3. Verification & Benchmarks

### 3.1 Run Verification Summary

| Verification Track | Result | Notes |
|---|---|---|
| **Frozen behavior checks** | **104 / 104 pass** | Contract & scenario tests covering chat templates, grammar, inference context, KV cache, library API/core, LoRA adapters, recurrent/hybrid memory, model loading/metadata/saving, quantization, sampling, tokenizer, and Unicode |
| **Performance criteria** | **9 / 9 pass** | All declared run performance checks passed (including `bench_sampler_apply.cpp` and `bench_tokenize_text.cpp`) |
| **Upstream unit test replay** | `63 passed, 1 failed` on both | Identical outcome on upstream and nano (`0` regressions) |

### 3.2 Post-Delivery Equivalence (`stories15M-q4_0.gguf`)

- **6 / 6 byte-identical outputs** when both trees are compiled identically and driven through the public C header `include/llama.h`:
  1. **Tokenize text** (ASCII, Unicode, CJK, emoji, whitespace — SentencePiece 32,000-token vocabulary)
  2. **Detokenize IDs to text** (with and without special tokens)
  3. **Greedy generation** (`"Once upon a time"`, 80 new tokens, temperature 0, 8 threads — identical text and all 80 token IDs)
  4. **Seeded sampling** (`"The little robot looked at the moon and"`, top-k 40, top-p 0.95, temp 0.8, seed 1234, 80 new tokens — identical text and all 80 token IDs)
  5. **Model metadata & load logs** (all 310 lines captured via `llama_log_set()` and model query APIs)
  6. **Refused / broken GGUF files** (truncated and missing files produce identical error logs and return `NULL`)

### 3.3 CPU Speed Benchmarks

Both trees compiled with one CMake command (`gcc 11.4.0`, Release `-O3`, CPU backend only, SSE4.2/AVX/AVX2/FMA/F16C/BMI2, OpenMP), tested with `stories15M` (15M parameters, Q4_0, 19 MB) on an Intel Xeon Gold 6442Y (median of 7 alternating runs):

| Benchmark | Unit | Original | Nano | Speedup |
|---|---|---:|---:|---:|
| Prompt evaluation, 64 tokens/call (8 threads) | tokens/s | 22,085 | 21,932 | **0.99×** |
| Generation, greedy (8 threads) | tokens/s | 2,877 | 2,883 | **1.00×** |
| Tokenize 736 kB source text (SentencePiece) | MB/s | 2.04 | 2.47 | **1.21×** |
| Tokenize 736 kB source text (BPE) | MB/s | 11.8 | 21.4 | **1.82×** |
| Sampler chain over 32,000 logits (top-k, top-p, temp, seeded) | samples/s | 18,584 | 17,864 | **0.96×** |
| Load 19 MB model file | ms | 28.5 | 29.2 | **0.98×** |

---

## 4. Verification Scope & Known Gaps

*nanolize* reports verification outcomes and boundaries explicitly rather than claiming complete equivalence:

- **Verification environment**: `gcc` / `g++ 11.4.0`, `CMake 4.4.5`, `Ninja 1.13.2`, `linux/x86_64`, CPU-only AVX2 build.
- **Edition scope (`selected`)**: This edition targets the core C/C++ inference library (`libllama`) for **x86 CPU and CUDA**. Non-x86 / non-CUDA backends, CLI executables (`llama-cli`, `llama-server`), conversion scripts, and the web UI were intentionally omitted.
- **Post-delivery benchmark scope**: Post-delivery equivalence and CPU speed checks used a single small GGUF model (`stories15M`, 19 MB) on CPU via the public `llama.h` C API. CUDA backend code in `ggml/` is preserved verbatim from upstream and was not separately benchmarked in the CPU demo.

---

## 5. Quick Start

### Building the Library

Requires a C++17 compiler (`gcc`/`clang`), CMake, and Ninja (or Make).

```bash
git clone https://github.com/nanolize/llama.cpp-nano.git
cd llama.cpp-nano

# Configure and build the core llama library (CPU)
cmake -B build -G Ninja   -DCMAKE_BUILD_TYPE=Release   -DLLAMA_BUILD_TOOLS=OFF   -DLLAMA_BUILD_EXAMPLES=OFF   -DLLAMA_BUILD_SERVER=OFF   -DLLAMA_BUILD_TESTS=ON
cmake --build build --parallel
```

Add `-DGGML_CUDA=ON` on systems with the CUDA toolkit to enable the preserved CUDA backend.

### Basic Usage (C API)

Link against `libllama` and include `include/llama.h`:

```c
#include "llama.h"
#include <stdio.h>

int main(void) {
    llama_backend_init();
    struct llama_model_params mparams = llama_model_default_params();
    struct llama_model * model = llama_model_load_from_file("model.gguf", mparams);
    if (!model) return 1;
    printf("Loaded model with %d params\n", (int) llama_model_n_params(model));
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
```

### Running Tests

```bash
# Run built CTest suite (including unit tests)
ctest --test-dir build --output-on-failure

# Frozen nanolize contract & scenario tests live under tests/nanolize_contracts/
ls tests/nanolize_contracts/
```

---

## 6. Repository Layout & Differences from Upstream

### Layout

- `src/` — Rewritten core C++ inference library (`63` rewritten files + preserved `src/models/` model graph builders)
- `include/` — Public C headers (`llama.h`, `llama-cpp.h`)
- `ggml/` — Preserved GGML tensor library (x86 CPU and CUDA backends)
- `common/` — Preserved common utilities
- `cmake/` & `CMakeLists.txt` — CMake build definitions
- `tests/` — Upstream unit tests plus `80` frozen contract, scenario, and benchmark files under `tests/nanolize_contracts/`

### Key Differences from Upstream (`115deee8`)

- **Rewritten `src/` core**: `64` core library files rewritten into `63` files (`−28.7%` tokens, `−29.7%` lines) while maintaining the public `llama.h` C ABI and behavior.
- **Scoped to x86 CPU & CUDA library core**: `3,231` files removed relative to upstream (other hardware backends, CLI tools, HTTP server, web UI, conversion scripts, Docker/CI/docs/dev configs).
- **Preserved documentation**: Upstream [`README.md`](README.md) is kept at the repository root with a top notice linking here (and links to removed docs/tools redirected to commit `115deee8`), and [`LICENSE`](LICENSE) is preserved verbatim.
- **Inspecting exact changes**: Commit 1 (`6f2ec5a8`) is the unmodified upstream snapshot at `115deee8`; Commit 2 (`4e53c4c3`) applies the nanolized rewrite and documentation. Later commits change this document only.

---

## 7. About *nanolize*, License & Citation

[*nanolize*](https://nvlabs.github.io/nanolize/) rewrites a repository from scratch into a nano one — cutting code tokens while preserving selected behaviors under frozen verification.

- **Project Page**: [nvlabs.github.io/nanolize/](https://nvlabs.github.io/nanolize/)
- **Documentation**: [ggeeyyi.github.io/nanolize-docs/](https://ggeeyyi.github.io/nanolize-docs/)
- **Organization**: [github.com/nanolize](https://github.com/nanolize)

### License & Attribution

This repository is a derivative work of [llama.cpp](https://github.com/ggml-org/llama.cpp) and remains licensed under the **MIT License** (see [`LICENSE`](LICENSE)). All original copyrights belong to The ggml authors and llama.cpp contributors.

### Citation

If you use this codebase, please cite the original **llama.cpp** project (and optionally ***nanolize***):

```bibtex
@misc{llamacpp,
  title        = {llama.cpp: LLM inference in C/C++},
  author       = {Georgi Gerganov and the ggml contributors},
  howpublished = {\url{https://github.com/ggml-org/llama.cpp}},
  year         = {2023}
}

@techreport{nanolize2026,
  title  = {nanolize Code with Agents},
  author = {{nanolize Contributors}},
  year   = {2026}
}
```

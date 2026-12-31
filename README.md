# Ultra-Efficient Rust AI Inference Engine

**A zero-dependency, pure-`std` Rust engine for multi-hop knowledge-graph traversal.**  
`65 KB` symmetric per-row `int8` weights · `~6.0 MB` Peak RSS · `100.0%` (800/800) **numerical** Hop 1–8 parity · Runtime-detected `AVX2` SIMD · Zero heap allocations per hop.

![Rust](https://img.shields.io/badge/Rust-pure--std-orange?logo=rust)
![Dependencies](https://img.shields.io/badge/dependencies-0-brightgreen)
![Parity](https://img.shields.io/badge/Hop%201--8%20parity-100.0%25-blue)
![Peak RSS](https://img.shields.io/badge/Peak%20RSS-6.01%20MB-informational)
![Release](https://img.shields.io/badge/release-v1.0.1-success)

---

## Why This Exists

Most multi-hop reasoning and vector-search stacks pull in gigabytes of Python runtimes, CUDA libraries, or heavy vector databases—even when the actual math is tiny.

This engine strips everything down to the bare metal:
- **Zero external crates.** Compiles with nothing but Rust's `std` library.
- **No GPU required.** Hand-written runtime-detected `AVX2` SIMD (`std::arch::x86_64`) with pure scalar fallbacks.
- **Tiny footprint.** `65.0 KB` symmetric per-row `int8` relation weights + `fp16` row scales and a `1,000.0 KB` entity bank (`2,000` × `128-D` L2-normalized vectors). Total process Peak RSS: **~6.0 MB**.
- **Deterministic & exact.** Hits **`100.0%` (800/800) Hop 1–8 numerical parity** against golden reference queries (Rust AVX2 vs. scalar reference).
- **Validated on real-world data.** Tested on held-out **WordNet-18RR** triples embedded with `all-MiniLM-L6-v2` (both against a random-weight control baseline and paired with `Qwen3-0.6B` in a 4-way GraphRAG benchmark on **8 GB RAM, Intel Core i5**).
- **Symmetric per-row `int8` quantization**, an `f32` entity bank, and fixed relation chains (not ternary/2-bit weights).
- **Configurable early-exit gating** (Phase 7) is an experimental confidence-threshold probe: on fixed 8-hop queries, stopping early changes the target node (e.g., `12.5%` at threshold `0.0` reflects only hop 1/8 being "confident"). It is **not** a drop-in lossless early-exit feature.

---

## How It Works

Given a starting entity vector and a sequence of up to 8 relation IDs (`Entity → r₁ → r₂ → … → r₈`), each hop:

1. **Quantized Mat-Vec (`src/quant.rs`):** Computes `y = (W_i8 @ x) * scale_fp16` into a pre-allocated scratch buffer via runtime-detected `AVX2` SIMD.
2. **L2 Normalization:** Re-normalizes the projected vector onto the unit hypersphere.
3. **Nearest-Entity Snap (`src/bank.rs`):** Finds the closest real entity in the bank via single-pass `AVX2` cosine similarity (and optionally computes the top-1 vs. top-2 confidence margin `top1_sim - top2_sim`).
4. **Adaptive Early-Exit (`src/engine.rs`):** Optionally halts traversal early when `margin >= threshold`, skipping redundant hops — experimental confidence-threshold probe only.

Zero heap allocations happen inside the hot loop—`state` and `scratch` buffers are reused across every hop with `copy_from_slice`.

---

## Benchmarks (v1.0.1)

All benchmarks were executed on CPU (**8 GB RAM, Intel Core i5**, Linux x86_64 with AVX2).

### 1. Synthetic Systems Benchmark (`N = 2,000`, Numerical Parity)

Dataset: **synthetic** `2,000` entities (`128-D`), `4` symmetric per-row `int8` relation matrices, `100` golden queries × `8` hops (`8,000` hops in the warm benchmark). Parity here measures *numerical* correctness (Rust AVX2 vs. scalar reference).

| Backend | Mat-vec `p50` | Scan `p50` | Hop 1–8 Parity | Index RAM Overhead |
| :--- | :---: | :---: | :---: | :---: |
| Scalar Brute-Force | `10.33 µs/hop` | `233.14 µs/hop` | `100.0%` | `0 KB` |
| **AVX2 Brute-Force (Default)** | **`10.29 µs/hop`** | **`35.41 µs/hop`** | **`100.0% (800/800)`** | **`0 KB`** |
| HNSW (`M=16, ef_c=200, ef_s=64`) | `10.45 µs/hop` | `56.83 µs/hop` | `81.5% (652/800)` | `1,095.25 KB` |

*(Unthrottled boost-clock run; Peak RSS: `6.03 MB`.)*

> **The Engineering Lesson:** Even with a verified HNSW index (`≥ 99%` single-hop unit-test recall, `238.52 ms` build), **sequential `AVX2` brute-force beats HNSW at `N = 2,000`** on latency, memory (`0 KB` index overhead), and exact multi-hop numerical parity (`100.0%` vs `81.5%`). The `81.5%` reflects both (a) compounding errors across 8 sequential hops and (b) synthetic query vectors lying far from dense clusters in the test set. `src/hnsw.rs` stays in the repo for when the bank scales past `N > 20,000`.

### 2. Real-World Semantic Evaluation (`WN18RR`, Held-Out Triples)

Script: `scripts/real_graph_eval.py`

- **Dataset:** Real WordNet-18RR subgraph (`2,000` entities, `2,069` triples, top 4 relations) mapped to English definitions via `wordnet-mlj12-definitions.txt`.
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (`384-D` → `128-D` PCA, L2-normalized).
- **Training:** `80%` train / `20%` held-out test split per relation. Fitted `128×128` orthogonal Procrustes relation matrices (`W = U Vᵀ`), exported as per-row `int8` + `fp16` scales (`65 KB` total).
- **Control:** Identical pipeline run with random `int8` noise matrices inside `inference_engine`.

**Rust `inference_engine` (`TRAINED` vs. `CONTROL`, self-loops unmasked):**

| Run | Hop 1–8 Exact Top-1 | HNSW Hop 1–8 | AVX2 Scan `p50` | Peak RSS |
| :--- | :---: | :---: | :---: | :---: |
| **`TRAINED` (Procrustes `int8`)** | **`1.0%`** *(Hop 2: `2.0%`)* | `1.0%` (8/800) | `35.28 µs/hop` | `6.05 MB` |
| `CONTROL` (random `int8` noise) | `0.0%` | `0.1%` (1/800) | `35.47 µs/hop` | `6.07 MB` |

**Held-Out 1-Hop Recall (before masking self-loops, vs. `0.5%` random Top-10):**

| Relation | Train | Test | Top-1 | Top-5 | Top-10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `_hypernym` | 646 | 152 | 1.3% | **36.8%** | **49.3%** |
| `_derivationally_related_form` | 826 | 221 | 0.0% | **57.0%** | **65.2%** |
| `_member_meronym` | 114 | 18 | 0.0% | **16.7%** | **33.3%** |
| `_has_part` | 69 | 23 | 0.0% | **34.8%** | **39.1%** |

*(With self-loops masked and candidate names deduplicated, Top-1 jumps sharply—see the `Qwen3-0.6B` benchmark below.)*

### 3. Neuro-Symbolic GraphRAG Benchmark: Engine vs. `Qwen3-0.6B` (`N = 414`)

Script: `scripts/qwen_ab_test.py` (raw outputs saved to `real_eval_run/ab_500_results.csv`)

Evaluated all **414 held-out WN18RR triples** on CPU (**8 GB RAM, Intel Core i5**) using `Qwen/Qwen3-0.6B` (`bfloat16`, `enable_thinking=False`, `max_new_tokens=20`, ~48 min total runtime).

**Harness controls:**
- Exact normalized **concept-name matching** (not list indices) against **all valid targets** for `(head, relation)`.
- **Deduplicated** candidate names so duplicate WordNet synsets never waste Top-5 slots.
- **Shuffled** candidate order to eliminate position-1 bias.
- **Random-candidate control** (`Qwen + 5 Random`) to verify retrieval quality drives the gain.

| Relation | `N` | Engine Top-1 *(masked)* | Engine Top-5 Recall *(ceiling)* | `Qwen3-0.6B` alone | `Qwen3-0.6B` + Engine Top-5 | `Qwen3-0.6B` + 5 Random *(control)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `_hypernym` | 152 | **19.7%** | 40.1% | 0.7% | 14.5% | 0.7% |
| `_derivationally_related_form` | 221 | **40.7%** | 62.0% | 7.7% | 30.8% | 1.4% |
| `_member_meronym` | 18 | **22.2%** | 27.8% | 0.0% | 16.7% | 0.0% |
| `_has_part` | 23 | **17.4%** | 43.5% | 0.0% | **17.4%** | 0.0% |
| **OVERALL** | **414** | **30.9%** | **51.4%** | **4.3%** | **23.4%** | **1.0%** |

**Key Findings:**
1. **7× better than standalone LLM:** `Engine Top-1` (**30.9%**) beats `Qwen3-0.6B` alone (**4.3%**) using only `65 KB` of `int8` weights, `~6 MB` Peak RSS, and `~35 µs/hop`.
2. **5× lift for a tiny LLM:** Providing the engine's Top-5 candidates lifts `Qwen3-0.6B` from **4.3% → 23.4%**.
3. **Retrieval quality drives the gain:** Giving `Qwen3-0.6B` 5 random candidates collapses accuracy to **1.0%**.
4. **Honest reranking gap:** `Qwen3-0.6B` actually **hurt** the engine's raw ranking (**30.9% → 23.4%**), only picking the right answer ~45% of the time when it was already present in Top-5 (**51.4%** recall ceiling). A stronger reranker/LLM is needed to unlock the full headroom between `30.9%` and `51.4%`.

### 4. Phase 7 — Adaptive Loop Gating (Experimental Confidence-Threshold Probe)

Single-pass `nearest_avx2_with_margin` trades exact hops for latency with a single threshold knob — **experimental confidence-threshold probe**: on fixed 8-hop queries, stopping early changes the target node, so parity drops are expected behavior, not a defect.

| Threshold | Avg Hops / Query | Parity | Latency / Query | Mode |
| :---: | :---: | :---: | :---: | :--- |
| `0.000` | `1.00` | `12.50%` | `~136 µs` | Aggressive exit |
| `0.010` | `1.62` | `20.25%` | `~192 µs` | Ultra-fast |
| `0.050` | `5.99` | `74.88%` | `~617 µs` | **~3× faster (~25% fewer hops)** |
| `0.100` | `7.87` | `98.38%` | `~1,265 µs` | **Near-exact (~33% faster)** |
| `off` | `8.00` | **`100.00%`** | `~1,887 µs` | **Exact default** |

---

## Architecture

| File | Purpose |
| :--- | :--- |
| `src/quant.rs` | Per-row symmetric `int8` + `fp16` mat-vec (`AVX2` + scalar fallback) and `int8_mat_vec_into` zero-alloc helper |
| `src/bank.rs` | Contiguous `f32` entity bank, `AVX2` dot product, and single-pass `nearest_avx2_with_margin` |
| `src/engine.rs` | Multi-hop loop with reusable scratch buffers (`run_query_avx2`, `run_query_avx2_gated`) |
| `src/hnsw.rs` | Pure-`std` HNSW index (ready for `N > 20,000` scaling) |
| `src/io_formats.rs` | Binary loaders + 4 KB (`4096`-byte) page-aligned bank writer/reader (`SSD streaming planned for v2.0`) |
| `src/main.rs` | Correctness checks, warm benchmarks, Peak RSS tracking, and Phase 7 threshold sweep |
| `scripts/real_graph_eval.py` | WN18RR + `all-MiniLM-L6-v2` Procrustes training & `TRAINED` vs. `CONTROL` Rust evaluation |
| `scripts/qwen_ab_test.py` | 4-way GraphRAG benchmark (`Qwen alone`, `Engine Top-1`, `Qwen + Eng5`, `Qwen + Rand5`) |

---

## Quick Start

```bash
git clone [https://github.com/mazi3012/Ultra-Efficient-Rust-AI-Inference-Engine.git](https://github.com/mazi3012/Ultra-Efficient-Rust-AI-Inference-Engine.git)
cd Ultra-Efficient-Rust-AI-Inference-Engine

# Run all 8 unit tests (AVX2 parity, HNSW recall, margin gating, 4 KB alignment)
cargo test

# Run full correctness check + warm benchmarks + early-exit sweep
cargo run --release

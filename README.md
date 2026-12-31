# Ultra-Efficient Rust AI Inference Engine

**A zero-dependency, pure-`std` Rust engine for multi-hop knowledge-graph traversal.**  
`65 KB` `int8` weights · `6.01 MB` Peak RSS · `100.0%` Hop 1–8 parity · Runtime-detected `AVX2` SIMD · Zero heap allocations per hop.

![Rust](https://img.shields.io/badge/Rust-pure--std-orange?logo=rust)
![Dependencies](https://img.shields.io/badge/dependencies-0-brightgreen)
![Parity](https://img.shields.io/badge/Hop%201--8%20parity-100.0%25-blue)
![Peak RSS](https://img.shields.io/badge/Peak%20RSS-6.01%20MB-informational)
![Release](https://img.shields.io/badge/release-v1.0-success)

---

## Why This Exists

Most multi-hop reasoning and vector-search stacks pull in gigabytes of Python runtimes, CUDA libraries, or heavy vector databases—even when the actual math is tiny.

This engine strips everything down to the bare metal:
- **Zero external crates.** Compiles with nothing but Rust's `std` library.
- **No GPU required.** Hand-written runtime-detected `AVX2` SIMD (`std::arch::x86_64`) with pure scalar fallbacks.
- **Tiny footprint.** `65.0 KB` symmetric per-row `int8` relation weights + `fp16` row scales and a `1,000.0 KB` entity bank (`2,000` × `128-D` L2-normalized vectors). Total process Peak RSS: **~6.0 MB**.
- **Deterministic & exact.** Hits **100.0% (800/800) Hop 1–8 parity** against golden reference queries.

---

## How It Works

Given a starting entity vector and a sequence of up to 8 relation IDs (`Entity → r₁ → r₂ → … → r₈`), each hop:

1. **Quantized Mat-Vec (`src/quant.rs`):** Computes `y = (W_i8 @ x) * scale_fp16` into a pre-allocated scratch buffer via runtime-detected `AVX2` SIMD.
2. **L2 Normalization:** Re-normalizes the projected vector onto the unit hypersphere.
3. **Nearest-Entity Snap (`src/bank.rs`):** Finds the closest real entity in the bank via single-pass `AVX2` cosine similarity (and optionally computes the top-1 vs. top-2 confidence margin `top1_sim - top2_sim`).
4. **Adaptive Early-Exit (`src/engine.rs`):** Optionally halts traversal early when `margin >= threshold`, skipping redundant hops.

Zero heap allocations happen inside the hot loop—`state` and `scratch` buffers are reused across every hop with `copy_from_slice`.

---

## Benchmarks (v1.0)

Dataset: `2,000` entities (`128-D`, `dbpedia_14`), `4` relation matrices (`int8`), `100` golden queries × `8` hops (`8,000` hops in the warm benchmark).

### Backend Comparison (`N = 2,000`)

| Backend | Mat-vec `p50` | Scan `p50` | Hop 1–8 Parity | Index RAM Overhead |
| :--- | :---: | :---: | :---: | :---: |
| Scalar Brute-Force | `10.33 µs/hop` | `233.14 µs/hop` | `100.0%` | `0 KB` |
| **AVX2 Brute-Force (Default)** | **`10.29 µs/hop`** | **`35.41 µs/hop`** | **`100.0% (800/800)`** | **`0 KB`** |
| HNSW (`M=16, ef_c=200, ef_s=64`) | `10.45 µs/hop` | `56.83 µs/hop` | `81.5% (652/800)` | `1,095.25 KB` |

*(Unthrottled boost-clock run; Peak RSS: `6.03 MB`.)*

> **The Engineering Lesson:** Even with a verified HNSW index (`≥ 99%` single-hop unit-test recall, `238.52 ms` build), **sequential `AVX2` brute-force beats HNSW at `N = 2,000`** on latency, memory (`0 KB` index overhead), and exact multi-hop parity (`100.0%` vs `81.5%` due to compounding errors across 8 hops). `src/hnsw.rs` stays in the repo for when the bank scales past `N > 20,000`.

### Adaptive Early-Exit Margin Gating (Phase 7)

Single-pass `nearest_avx2_with_margin` trades exact hops for latency with a single threshold knob:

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
| `src/io_formats.rs` | Binary loaders + 4 KB (`4096`-byte) page-aligned bank writer/reader (`O_DIRECT` / `io_uring` ready) |
| `src/main.rs` | Correctness checks, warm benchmarks, Peak RSS tracking, and Phase 7 threshold sweep |

---

## Quick Start

```bash
git clone [https://github.com/mazi3012/Ultra-Efficient-Rust-AI-Inference-Engine.git](https://github.com/mazi3012/Ultra-Efficient-Rust-AI-Inference-Engine.git)
cd Ultra-Efficient-Rust-AI-Inference-Engine

# Run all 8 unit tests (AVX2 parity, HNSW recall, margin gating, 4 KB alignment)
cargo test

# Run full correctness check + warm benchmarks + early-exit sweep
cargo run --release

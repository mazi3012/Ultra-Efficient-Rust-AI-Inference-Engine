# Ultra-Efficient Rust AI Inference Engine

**A zero-dependency, pure-`std` Rust engine for multi-hop knowledge-graph traversal.**  
`65 KB` symmetric per-row `int8` weights · `6.01 MB` Peak RSS · `100.0%` (800/800) **numerical** Hop 1–8 parity · Runtime-detected `AVX2` SIMD · Zero heap allocations per hop.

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
- **Deterministic & exact.** Hits **`100.0%` (800/800) Hop 1–8 numerical parity** against golden reference queries — this proves the Rust AVX2 implementation matches the reference math across 8 hops, **NOT** semantic accuracy on held-out real-world triples yet.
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

## Benchmarks (v1.0)

Dataset: **synthetic** `2,000` entities (`128-D`), `4` symmetric per-row `int8` relation matrices, `100` golden queries × `8` hops (`8,000` hops in the warm benchmark). Note: parity here is *numerical* (Rust AVX2 vs. scalar reference), not semantic accuracy on a real KG benchmark.

### Backend Comparison (`N = 2,000`)

| Backend | Mat-vec `p50` | Scan `p50` | Hop 1–8 Parity | Index RAM Overhead |
| :--- | :---: | :---: | :---: | :---: |
| Scalar Brute-Force | `10.33 µs/hop` | `233.14 µs/hop` | `100.0%` | `0 KB` |
| **AVX2 Brute-Force (Default)** | **`10.29 µs/hop`** | **`35.41 µs/hop`** | **`100.0% (800/800)`** | **`0 KB`** |
| HNSW (`M=16, ef_c=200, ef_s=64`) | `10.45 µs/hop` | `56.83 µs/hop` | `81.5% (652/800)` | `1,095.25 KB` |

*(Unthrottled boost-clock run; Peak RSS: `6.03 MB`.)*

> **The Engineering Lesson:** Even with a verified HNSW index (`≥ 99%` single-hop unit-test recall, `238.52 ms` build), **sequential `AVX2` brute-force beats HNSW at `N = 2,000`** on latency, memory (`0 KB` index overhead), and exact multi-hop numerical parity (`100.0%` vs `81.5%`). The `81.5%` reflects both (a) compounding errors across 8 sequential hops and (b) synthetic query vectors lying far from dense clusters in the test set. `src/hnsw.rs` stays in the repo for when the bank scales past `N > 20,000`.

### Phase 7 — Adaptive Loop Gating (Experimental Confidence-Threshold Probe)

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

---

## Quick Start

```bash
git clone https://github.com/mazi3012/Ultra-Efficient-Rust-AI-Inference-Engine.git
cd Ultra-Efficient-Rust-AI-Inference-Engine

# Run all 8 unit tests (AVX2 parity, HNSW recall, margin gating, 4 KB alignment)
cargo test

# Run full correctness check + warm benchmarks + early-exit sweep
cargo run --release

---

## Installation

### From GitHub Releases (Recommended)

Download the pre-built Linux x86_64 binary from the latest [GitHub Release](https://github.com/mazi3012/Ultra-Efficient-Rust-AI-Inference-Engine/releases/latest):

```bash
# Linux x86_64 (requires glibc 2.17+, AVX2 CPU)
curl -L -o inference_engine.tar.gz https://github.com/mazi3012/Ultra-Efficient-Rust-AI-Inference-Engine/releases/latest/download/inference_engine-linux-x86_64.tar.gz
tar -xzf inference_engine.tar.gz
./inference_engine --help
```

### From Source (Cargo)

```bash
git clone https://github.com/mazi3012/Ultra-Efficient-Rust-AI-Inference-Engine.git
cd Ultra-Efficient-Rust-AI-Inference-Engine
cargo install --path .
```

Or build manually:
```bash
cargo build --release
./target/release/inference_engine
```

**Requirements:** Rust 1.78+, Linux x86_64 with AVX2 support.

---

## Next / Evaluation Roadmap

- **Held-out real-graph-triple accuracy benchmark**: Add a random-weight control baseline and evaluate on a public knowledge-graph triple set (e.g., FB15k, WN18) to measure semantic accuracy beyond numerical parity.
- **Phase 8 / v2.0** — 4 KB-aligned flat disk bank + `madvise`/`pread` backend for SSD streaming.
- **Phase 9** — Linux `io_uring + O_DIRECT` async prefetch bus to hide SSD random-read latency during multi-hop traversal.
- **Phase 10** — Qwen3.5-4B bridge (CLI / JSON protocol) & final benchmark comparing Peak RAM, Hop-8 Accuracy, Latency/hop, and Token Overhead against standard dense LLM + RAG.

---

## License

MIT

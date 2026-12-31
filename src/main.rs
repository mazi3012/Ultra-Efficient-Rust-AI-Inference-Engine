mod io_formats;
mod quant;
mod bank;
mod engine;
mod hnsw;

use std::fs;
use std::time::{Duration, Instant};
use engine::InferenceEngine;
use io_formats::{GoldenQuery, Int8Relation};
use bank::EntityBank;
use hnsw::HnswIndex;
use quant::int8_mat_vec;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print_help();
        return;
    }
    if args.iter().any(|a| a == "--version" || a == "-V") {
        println!("inference_engine {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    
    // Load all data
    println!("Loading weights...");
    let (relations, num_rel, dim) = Int8Relation::load_all("weights_int8.bin");
    assert_eq!(num_rel, 4, "expected num_rel=4");
    assert_eq!(dim, 128, "expected dim=128");

    println!("Loading entity bank...");
    let bank = EntityBank::load("test_bank.bin");
    assert_eq!(bank.num_entities(), 2000, "expected num_entities=2000");
    assert_eq!(bank.dim(), dim, "bank dim mismatch");

    println!("Loading golden queries...");
    let (queries, num_queries, num_hops) = GoldenQuery::load_all("golden_queries.bin");
    assert_eq!(num_queries, 100, "expected num_queries=100");
    assert_eq!(num_hops, 8, "expected num_hops=8");

    let weight_kb = relations
        .iter()
        .map(|r| r.weights.len() + r.scales.len() * 2)
        .sum::<usize>() as f64
        / 1024.0;
    let bank_kb = bank.size_kb();

    println!("Packed weights: {:.1} KB", weight_kb);
    println!("Entity bank: {:.1} KB", bank_kb);

    // Build HNSW index (proper defaults for 2,000 entities)
    let m = 16;
    let ef_construction = 200;
    let ef_search = 64;
    println!(
        "\nBuilding HNSW index (M={}, ef_construction={}, ef_search={})...",
        m, ef_construction, ef_search
    );
    let hnsw_build_start = Instant::now();
    let mut hnsw = HnswIndex::new(m, ef_construction, ef_search);
    hnsw.build(&bank);
    let hnsw_build_time = hnsw_build_start.elapsed();
    println!("HNSW build time: {:.2} ms", hnsw_build_time.as_secs_f64() * 1000.0);
    println!("HNSW index size: {:.2} KB", hnsw.size_kb());

    // Create engine
    let engine = InferenceEngine::new(relations, bank);

    // --- Correctness Run (Brute-Force AVX2) ---
    println!("\n=== Correctness Run (AVX2 Brute-Force) ===");
    let start = Instant::now();
    let results = engine.run_all(&queries);
    let elapsed = start.elapsed();

    print!("Per-hop parity:");
    for pct in results.per_hop_parity() {
        print!(" {:.1}", pct);
    }
    println!(" %");
    println!("Overall Hop 1–8 parity: {:.1}%", results.overall_parity());
    println!("Total time: {:.2} ms", elapsed.as_secs_f64() * 1000.0);
    println!("Avg mat-vec: {:.2} µs/hop", results.avg_matvec_us());
    println!("Avg scan:   {:.2} µs/hop", results.avg_scan_us());

    // --- Correctness Run (HNSW) ---
    println!("\n=== HNSW Correctness Run ===");
    let mut hnsw_correct = 0usize;
    let mut hnsw_total = 0usize;
    let hnsw_start = Instant::now();
    for q in &queries {
        let mut vec = engine.bank.get(q.start_id).to_vec();
        for hop in 0..num_hops {
            let rel_idx = q.rel_ids[hop] as usize;
            let relation = &engine.relations[rel_idx];

            vec = int8_mat_vec(&relation.weights, &relation.scales, &vec, engine.dim);
            quant::l2_normalize(&mut vec);

            let (pred_idx, _) = hnsw.search(&vec, &engine.bank);

            if pred_idx == q.expected[hop] as usize {
                hnsw_correct += 1;
            }
            hnsw_total += 1;

            // Snap to bank vector for next hop (bank is already L2-normalized)
            vec = engine.bank.get(pred_idx).to_vec();
        }
    }
    let hnsw_elapsed = hnsw_start.elapsed();
    println!(
        "HNSW Overall Hop 1–8 parity: {:.1}% ({}/{})",
        hnsw_correct as f64 / hnsw_total as f64 * 100.0,
        hnsw_correct,
        hnsw_total
    );
    println!("HNSW Total time: {:.2} ms", hnsw_elapsed.as_secs_f64() * 1000.0);

    // --- Warm Benchmark ---
    println!("\n=== Warm Benchmark ===");
    let warmup_ops = 100;
    let bench_ops = 10; // 10 iterations × 100 queries × 8 hops = 8,000 total hops
    let total_hops = bench_ops * num_queries * num_hops;

    for _ in 0..warmup_ops {
        for q in &queries {
            engine.run_query_avx2(q);
        }
    }

    // 1. Scalar brute-force scan
    let mut all_matvec_scalar = Vec::with_capacity(total_hops);
    let mut all_scan_scalar = Vec::with_capacity(total_hops);
    let bench_start = Instant::now();
    for _ in 0..bench_ops {
        for q in &queries {
            let r = engine.run_query(q);
            all_matvec_scalar.extend(r.matvec_times);
            all_scan_scalar.extend(r.scan_times);
        }
    }
    let scalar_elapsed = bench_start.elapsed();

    println!(
        "\n--- Scalar Brute-Force Scan ({} iter × {} queries × {} hops = {} hops) ---",
        bench_ops, num_queries, num_hops, total_hops
    );
    println!("Total time: {:.2} ms", scalar_elapsed.as_secs_f64() * 1000.0);
    print_stats("Mat-vec", &all_matvec_scalar);
    print_stats("Scan   ", &all_scan_scalar);

    // 2. AVX2 brute-force scan
    let mut all_matvec_avx2 = Vec::with_capacity(total_hops);
    let mut all_scan_avx2 = Vec::with_capacity(total_hops);
    let bench_start = Instant::now();
    for _ in 0..bench_ops {
        for q in &queries {
            let r = engine.run_query_avx2(q);
            all_matvec_avx2.extend(r.matvec_times);
            all_scan_avx2.extend(r.scan_times);
        }
    }
    let avx2_elapsed = bench_start.elapsed();

    println!("\n--- AVX2 Brute-Force Scan ---");
    println!("Total time: {:.2} ms", avx2_elapsed.as_secs_f64() * 1000.0);
    print_stats("Mat-vec", &all_matvec_avx2);
    print_stats("Scan   ", &all_scan_avx2);

    // 3. HNSW scan
    let mut all_matvec_hnsw = Vec::with_capacity(total_hops);
    let mut all_scan_hnsw = Vec::with_capacity(total_hops);
    let bench_start = Instant::now();
    for _ in 0..bench_ops {
        for q in &queries {
            let mut vec = engine.bank.get(q.start_id).to_vec();
            for hop in 0..num_hops {
                let rel_idx = q.rel_ids[hop] as usize;
                let relation = &engine.relations[rel_idx];

                let matvec_start = Instant::now();
                vec = int8_mat_vec(&relation.weights, &relation.scales, &vec, engine.dim);
                quant::l2_normalize(&mut vec);
                all_matvec_hnsw.push(matvec_start.elapsed());

                let scan_start = Instant::now();
                let (pred_idx, _) = hnsw.search(&vec, &engine.bank);
                all_scan_hnsw.push(scan_start.elapsed());

                // Fixed: snap to bank vector between hops
                vec = engine.bank.get(pred_idx).to_vec();
            }
        }
    }
    let hnsw_bench_elapsed = bench_start.elapsed();

    println!(
        "\n--- HNSW Scan (M={}, ef_construction={}, ef_search={}) ---",
        m, ef_construction, ef_search
    );
    println!("Total time: {:.2} ms", hnsw_bench_elapsed.as_secs_f64() * 1000.0);
    print_stats("Mat-vec", &all_matvec_hnsw);
    print_stats("Scan   ", &all_scan_hnsw);

    // --- Peak RSS ---
    if let Ok(rss_kb) = read_peak_rss_kb() {
        println!(
            "\nPeak RSS: {:.2} MB ({:.1} KB)",
            rss_kb as f64 / 1024.0,
            rss_kb
        );
    }

    // --- Phase 7: Adaptive Early-Exit Gating Threshold Sweep ---
    println!("\n--- Phase 7: Early-Exit Gating Threshold Sweep ---");
    println!("{:<10} {:>10} {:>10} {:>12} {:>14}", "Thresh", "AvgHops", "Parity%", "us/hop", "us/query");
    let thresholds: [f32; 6] = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10];
    for &t in &thresholds {
        let (_agg, total_hops, avg_hops, parity_pct, us_per_hop, us_per_query) =
            engine.run_gated_all(&queries, Some(t));
        println!(
            "{:<10.3} {:>10.2} {:>10.2} {:>12.2} {:>14.2}",
            t, avg_hops, parity_pct, us_per_hop, us_per_query
        );
        let _ = total_hops;
    }
    // Baseline: no gating (all 8 hops)
    let (_agg, _th, avg_hops, parity_pct, us_per_hop, us_per_query) =
        engine.run_gated_all(&queries, None);
    println!(
        "{:<10} {:>10.2} {:>10.2} {:>12.2} {:>14.2}",
        "off", avg_hops, parity_pct, us_per_hop, us_per_query
    );
}

fn print_stats(label: &str, times: &[Duration]) {
    let (p50, p95, p99) = percentile(times);
    let avg = avg_us(times);
    println!(
        "{} (µs/hop): p50={:.2}  p95={:.2}  p99={:.2}  avg={:.2}",
        label, p50, p95, p99, avg
    );
}

fn percentile(times: &[Duration]) -> (f64, f64, f64) {
    if times.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut sorted: Vec<f64> = times.iter().map(|d| d.as_secs_f64() * 1_000_000.0).collect();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = sorted.len();
    let p50 = sorted[(0.50 * (n - 1) as f64).round() as usize];
    let p95 = sorted[(0.95 * (n - 1) as f64).round() as usize];
    let p99 = sorted[(0.99 * (n - 1) as f64).round() as usize];
    (p50, p95, p99)
}

fn avg_us(times: &[Duration]) -> f64 {
    if times.is_empty() {
        return 0.0;
    }
    let sum: f64 = times.iter().map(|d| d.as_secs_f64() * 1_000_000.0).sum();
    sum / times.len() as f64
}

fn read_peak_rss_kb() -> Result<usize, std::io::Error> {
    let status = fs::read_to_string("/proc/self/status")?;
    for line in status.lines() {
        if line.starts_with("VmHWM:") {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 2 {
                return Ok(parts[1].parse().unwrap_or(0));
            }
        }
    }
    Ok(0)
}

fn print_help() {
    println!(r#"Ultra-Efficient Rust AI Inference Engine v{} 

A zero-dependency, pure-std Rust engine for multi-hop knowledge-graph traversal.

USAGE:
    inference_engine [OPTIONS]

OPTIONS:
    -h, --help       Print this help message
    -V, --version    Print version info

The engine loads weights_int8.bin, test_bank.bin, and golden_queries.bin
from the current working directory, then runs correctness checks and benchmarks.

EXAMPLES:
    cargo run --release          # Run full benchmark suite
    ./inference_engine --version # Print version
    ./inference_engine --help    # Show this help

DATA FILES REQUIRED:
    weights_int8.bin    - 4 relations × 128×128 int8 + fp16 row scales (~65 KB)
    test_bank.bin       - 2,000 entities × 128-D f32 vectors (~1 MB)
    golden_queries.bin  - 100 queries × 8-hop chains

For more info: https://github.com/mazi3012/Ultra-Efficient-Rust-AI-Inference-Engine
"#, env!("CARGO_PKG_VERSION"));
}

use crate::io_formats::{GoldenQuery, Int8Relation};
use crate::quant::{int8_mat_vec_into, l2_normalize};
use crate::bank::EntityBank;
use std::time::{Duration, Instant};

/// Result of a single query execution.
#[derive(Debug, Clone)]
pub struct QueryResult {
    #[allow(dead_code)]
    pub predictions: Vec<usize>,      // predicted entity per hop
    pub correct: Vec<bool>,           // correctness per hop
    pub matvec_times: Vec<Duration>,  // mat-vec time per hop
    pub scan_times: Vec<Duration>,    // NN scan time per hop
}

/// Multi-hop inference engine.
pub struct InferenceEngine {
    pub relations: Vec<Int8Relation>,
    pub bank: EntityBank,
    pub dim: usize,
}

impl InferenceEngine {
    pub fn new(relations: Vec<Int8Relation>, bank: EntityBank) -> Self {
        let dim = relations.first().map(|r| r.dim).unwrap_or(0);
        assert!(relations.iter().all(|r| r.dim == dim), "all relations must have same dim");
        assert_eq!(bank.dim(), dim, "bank dim must match relation dim");
        Self { relations, bank, dim }
    }

    /// Execute a single query, returning per-hop predictions, correctness, and timing.
    pub fn run_query(&self, query: &GoldenQuery) -> QueryResult {
        let num_hops = query.rel_ids.len();
        let mut predictions = Vec::with_capacity(num_hops);
        let mut correct = Vec::with_capacity(num_hops);
        let mut matvec_times = Vec::with_capacity(num_hops);
        let mut scan_times = Vec::with_capacity(num_hops);

        let mut state = self.bank.get(query.start_id).to_vec();
        l2_normalize(&mut state);
        let mut scratch = vec![0.0f32; self.dim];

        for h in 0..num_hops {
            let rel_idx = query.rel_ids[h];
            let relation = &self.relations[rel_idx];

            // Mat-vec multiply into scratch (zero per-hop heap allocation)
            let matvec_start = Instant::now();
            int8_mat_vec_into(&relation.weights, &relation.scales, &state, &mut scratch, self.dim);
            let matvec_elapsed = matvec_start.elapsed();

            // L2 normalize scratch
            l2_normalize(&mut scratch);

            // Nearest neighbor search
            let scan_start = Instant::now();
            let pred = self.bank.nearest(&scratch);
            let scan_elapsed = scan_start.elapsed();

            predictions.push(pred);
            correct.push(pred == query.expected[h]);
            matvec_times.push(matvec_elapsed);
            scan_times.push(scan_elapsed);

            // Snap to bank vector for next hop: reuse `state` allocation (no to_vec)
            state.copy_from_slice(self.bank.get(pred));
        }

        QueryResult {
            predictions,
            correct,
            matvec_times,
            scan_times,
        }
    }

    /// Execute a single query with AVX2 brute-force scan, returning per-hop predictions, correctness, and timing.
    #[cfg(target_arch = "x86_64")]
    pub fn run_query_avx2(&self, query: &GoldenQuery) -> QueryResult {
        let num_hops = query.rel_ids.len();
        let mut predictions = Vec::with_capacity(num_hops);
        let mut correct = Vec::with_capacity(num_hops);
        let mut matvec_times = Vec::with_capacity(num_hops);
        let mut scan_times = Vec::with_capacity(num_hops);

        let mut state = self.bank.get(query.start_id).to_vec();
        l2_normalize(&mut state);
        let mut scratch = vec![0.0f32; self.dim];

        for h in 0..num_hops {
            let rel_idx = query.rel_ids[h];
            let relation = &self.relations[rel_idx];

            // Mat-vec multiply into scratch (zero per-hop heap allocation)
            let matvec_start = Instant::now();
            int8_mat_vec_into(&relation.weights, &relation.scales, &state, &mut scratch, self.dim);
            let matvec_elapsed = matvec_start.elapsed();

            // L2 normalize scratch
            l2_normalize(&mut scratch);

            // Nearest neighbor search (AVX2)
            let scan_start = Instant::now();
            let pred = self.bank.nearest_avx2(&scratch);
            let scan_elapsed = scan_start.elapsed();

            predictions.push(pred);
            correct.push(pred == query.expected[h]);
            matvec_times.push(matvec_elapsed);
            scan_times.push(scan_elapsed);

            // Snap to bank vector for next hop: reuse `state` allocation (no to_vec)
            state.copy_from_slice(self.bank.get(pred));
        }

        QueryResult {
            predictions,
            correct,
            matvec_times,
            scan_times,
        }
    }

    /// Execute a single query with AVX2 brute-force scan and adaptive early-exit gating.
    ///
    /// If `early_exit_threshold` is `Some(threshold)`, the scan computes the top-1/top-2 margin
    /// on every hop. When `margin >= threshold`, the remaining hops are skipped (early exit),
    /// because the top-1 match is confident. Returns per-hop results plus gating diagnostics:
    /// (hops_executed, avg_hops_per_query, parity_pct vs full execution).
    #[cfg(target_arch = "x86_64")]
    pub fn run_query_avx2_gated(
        &self,
        query: &GoldenQuery,
        early_exit_threshold: Option<f32>,
    ) -> (QueryResult, usize, f32, f32) {
        let num_hops = query.rel_ids.len();
        let mut predictions = Vec::with_capacity(num_hops);
        let mut correct = Vec::with_capacity(num_hops);
        let mut matvec_times = Vec::with_capacity(num_hops);
        let mut scan_times = Vec::with_capacity(num_hops);

        let mut state = self.bank.get(query.start_id).to_vec();
        l2_normalize(&mut state);
        let mut scratch = vec![0.0f32; self.dim];

        let mut hops_executed = 0usize;
        let mut early_exited = false;

        for h in 0..num_hops {
            // Early exit: skip remaining hops if already decided
            if early_exited {
                break;
            }

            let rel_idx = query.rel_ids[h];
            let relation = &self.relations[rel_idx];

            // Mat-vec multiply into scratch (zero per-hop heap allocation)
            let matvec_start = Instant::now();
            int8_mat_vec_into(&relation.weights, &relation.scales, &state, &mut scratch, self.dim);
            let matvec_elapsed = matvec_start.elapsed();

            // L2 normalize scratch
            l2_normalize(&mut scratch);

            // Nearest neighbor search (AVX2) with margin
            let scan_start = Instant::now();
            let (pred, _top1_sim, margin) = self.bank.nearest_avx2_with_margin(&scratch);
            let scan_elapsed = scan_start.elapsed();

            hops_executed += 1;

            predictions.push(pred);
            correct.push(pred == query.expected[h]);
            matvec_times.push(matvec_elapsed);
            scan_times.push(scan_elapsed);

            // Early-exit gate: if margin exceeds threshold, stop processing further hops
            if let Some(threshold) = early_exit_threshold {
                if margin >= threshold {
                    early_exited = true;
                }
            }

            // Snap to bank vector for next hop: reuse `state` allocation (no to_vec)
            state.copy_from_slice(self.bank.get(pred));
        }

        // Parity vs full 8-hop execution: fraction of executed hops that were correct
        let parity_pct = if hops_executed > 0 {
            correct.iter().filter(|&&c| c).count() as f32 / hops_executed as f32 * 100.0
        } else {
            0.0
        };

        (
            QueryResult {
                predictions,
                correct,
                matvec_times,
                scan_times,
            },
            hops_executed,
            hops_executed as f32, // avg hops per query (single query)
            parity_pct,
        )
    }

    #[cfg(not(target_arch = "x86_64"))]
    pub fn run_query_avx2_gated(
        &self,
        query: &GoldenQuery,
        _early_exit_threshold: Option<f32>,
    ) -> (QueryResult, usize, f32, f32) {
        // Fallback to scalar with gating disabled
        let result = self.run_query(query);
        let hops_executed = result.correct.len();
        let parity_pct = if hops_executed > 0 {
            result.correct.iter().filter(|&&c| c).count() as f32 / hops_executed as f32 * 100.0
        } else {
            0.0
        };
        (result, hops_executed, hops_executed as f32, parity_pct)
    }

    /// Batch runner for gated queries: sweeps thresholds and returns avg hops/query, parity %, latency.
    pub fn run_gated_all(
        &self,
        queries: &[GoldenQuery],
        early_exit_threshold: Option<f32>,
    ) -> (AggregateResults, usize, f32, f64, f64, f64) {
        let num_hops = queries.first().map(|q| q.rel_ids.len()).unwrap_or(0);
        let mut total_hops_executed = 0usize;
        let mut total_executed_correct = 0usize;
        let mut total_possible_correct = 0usize;
        let mut all_matvec_times = Vec::new();
        let mut all_scan_times = Vec::new();
        let mut total_matvec = Duration::ZERO;
        let mut total_scan = Duration::ZERO;

        for query in queries {
            let (result, hops_executed, _avg, _parity_pct) =
                self.run_query_avx2_gated(query, early_exit_threshold);
            total_hops_executed += hops_executed;
            total_executed_correct += result.correct.iter().filter(|&&c| c).count();
            total_possible_correct += num_hops;
            for h in 0..result.correct.len() {
                total_matvec += result.matvec_times[h];
                total_scan += result.scan_times[h];
                all_matvec_times.push(result.matvec_times[h]);
                all_scan_times.push(result.scan_times[h]);
            }
        }

        let num_queries = queries.len();
        let avg_hops_per_query = total_hops_executed as f64 / num_queries as f64;
        // Parity %: correct predictions among all possible hops (vs full 8-hop execution)
        let parity_pct =
            total_executed_correct as f64 / total_possible_correct as f64 * 100.0;
        let total_latency_us = (total_matvec + total_scan).as_secs_f64() * 1_000_000.0;
        let avg_latency_us_per_hop =
            total_latency_us / total_hops_executed as f64;
        let avg_latency_us_per_query = total_latency_us / num_queries as f64;

        let agg = AggregateResults {
            num_queries,
            num_hops,
            hop_correct: vec![0; num_hops],
            total_matvec,
            total_scan,
            all_matvec_times,
            all_scan_times,
        };

        (
            agg,
            total_hops_executed,
            avg_hops_per_query as f32,
            parity_pct,
            avg_latency_us_per_hop,
            avg_latency_us_per_query,
        )
    }

    /// Run all queries and aggregate results.
    pub fn run_all(&self, queries: &[GoldenQuery]) -> AggregateResults {
        let num_hops = queries.first().map(|q| q.rel_ids.len()).unwrap_or(0);
        let mut hop_correct = vec![0usize; num_hops];
        let mut total_matvec = Duration::ZERO;
        let mut total_scan = Duration::ZERO;
        let mut all_matvec_times = Vec::new();
        let mut all_scan_times = Vec::new();

        for query in queries {
            let result = self.run_query(query);
            for h in 0..num_hops {
                if result.correct[h] {
                    hop_correct[h] += 1;
                }
                total_matvec += result.matvec_times[h];
                total_scan += result.scan_times[h];
                all_matvec_times.push(result.matvec_times[h]);
                all_scan_times.push(result.scan_times[h]);
            }
        }

        let num_queries = queries.len();
        AggregateResults {
            num_queries,
            num_hops,
            hop_correct,
            total_matvec,
            total_scan,
            all_matvec_times,
            all_scan_times,
        }
    }
}

/// Aggregated results across all queries.
pub struct AggregateResults {
    pub num_queries: usize,
    pub num_hops: usize,
    pub hop_correct: Vec<usize>,
    pub total_matvec: Duration,
    pub total_scan: Duration,
    #[allow(dead_code)]
    pub all_matvec_times: Vec<Duration>,
    #[allow(dead_code)]
    pub all_scan_times: Vec<Duration>,
}

impl AggregateResults {
    /// Overall correctness percentage.
    pub fn overall_parity(&self) -> f64 {
        let total_correct: usize = self.hop_correct.iter().sum();
        let total = self.num_queries * self.num_hops;
        total_correct as f64 / total as f64 * 100.0
    }

    /// Per-hop correctness percentage.
    pub fn per_hop_parity(&self) -> Vec<f64> {
        self.hop_correct.iter()
            .map(|&c| c as f64 / self.num_queries as f64 * 100.0)
            .collect()
    }

    /// Average mat-vec time per hop in microseconds.
    pub fn avg_matvec_us(&self) -> f64 {
        self.total_matvec.as_secs_f64() * 1_000_000.0 / (self.num_queries * self.num_hops) as f64
    }

    /// Average scan time per hop in microseconds.
    pub fn avg_scan_us(&self) -> f64 {
        self.total_scan.as_secs_f64() * 1_000_000.0 / (self.num_queries * self.num_hops) as f64
    }

    /// Compute percentile from sorted durations.
    #[allow(dead_code)]
    fn percentile(times: &[Duration], p: f64) -> f64 {
        if times.is_empty() {
            return 0.0;
        }
        let mut sorted = times.to_vec();
        sorted.sort();
        let idx = ((p / 100.0) * (sorted.len() - 1) as f64).round() as usize;
        sorted[idx].as_secs_f64() * 1_000_000.0
    }

    /// Mat-vec latency percentiles (p50, p95, p99) in microseconds.
    #[allow(dead_code)]
    pub fn matvec_percentiles(&self) -> (f64, f64, f64) {
        (
            Self::percentile(&self.all_matvec_times, 50.0),
            Self::percentile(&self.all_matvec_times, 95.0),
            Self::percentile(&self.all_matvec_times, 99.0),
        )
    }

    /// Scan latency percentiles (p50, p95, p99) in microseconds.
    #[allow(dead_code)]
    pub fn scan_percentiles(&self) -> (f64, f64, f64) {
        (
            Self::percentile(&self.all_scan_times, 50.0),
            Self::percentile(&self.all_scan_times, 95.0),
            Self::percentile(&self.all_scan_times, 99.0),
        )
    }
}
//! In-RAM HNSW (Hierarchical Navigable Small World) index for approximate nearest neighbor search.
//! Pure std implementation, zero external dependencies.

use crate::bank::EntityBank;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

/// A node in the HNSW graph.
#[derive(Debug)]
struct HnswNode {
    connections: Vec<Vec<usize>>,
}

/// Distance-based search state for priority queues.
/// dist = 1.0 - cosine_similarity (smaller = better match)
#[derive(Debug, Clone, Copy)]
struct SearchState {
    entity_idx: usize,
    dist: f32,
}

impl PartialEq for SearchState {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist && self.entity_idx == other.entity_idx
    }
}

impl Eq for SearchState {}

impl PartialOrd for SearchState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SearchState {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .partial_cmp(&other.dist)
            .unwrap_or(Ordering::Equal)
            .then_with(|| self.entity_idx.cmp(&other.entity_idx))
    }
}

/// HNSW index for cosine similarity search.
#[derive(Debug)]
pub struct HnswIndex {
    nodes: Vec<HnswNode>,
    max_layer: usize,
    entry_point: usize,
    dim: usize,
    num_entities: usize,
    m: usize,
    m_max0: usize,
    ef_construction: usize,
    ef_search: usize,
}

impl HnswIndex {
    pub fn new(m: usize, ef_construction: usize, ef_search: usize) -> Self {
        let m_max0 = 2 * m;
        Self {
            nodes: Vec::new(),
            max_layer: 0,
            entry_point: 0,
            dim: 0,
            num_entities: 0,
            m,
            m_max0,
            ef_construction,
            ef_search,
        }
    }

    pub fn build(&mut self, bank: &EntityBank) {
        self.dim = bank.dim();
        self.num_entities = bank.num_entities();
        self.nodes = Vec::with_capacity(self.num_entities);

        if self.num_entities == 0 {
            return;
        }

        self.nodes.push(HnswNode {
            connections: vec![Vec::new()],
        });
        self.entry_point = 0;
        self.max_layer = 0;

        for entity_idx in 1..self.num_entities {
            self.insert_entity(entity_idx, bank);
        }
    }

    fn random_layer(&self) -> usize {
        use std::cell::Cell;
        thread_local! {
            static RNG_STATE: Cell<u64> = const { Cell::new(0x9E3779B97F4A7C15) };
        }

        let r = RNG_STATE.with(|state| {
            let mut x = state.get();
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            state.set(x);
            x.wrapping_mul(0x2545F4914F6CDD1D)
        });

        let u = (r as f64 / u64::MAX as f64).max(1e-9);
        let level = (-(u.ln()) * (1.0 / (self.m as f64).ln())).floor() as usize;
        level.min(30)
    }

    fn insert_entity(&mut self, entity_idx: usize, bank: &EntityBank) {
        let query = bank.get(entity_idx);
        let layer = self.random_layer();
        let old_max_layer = self.max_layer;
        let mut current_entry = self.entry_point;

        // Push new node first so entity_idx is always a valid index
        self.nodes.push(HnswNode {
            connections: vec![Vec::new(); layer + 1],
        });

        // 1. Greedy descent through layers strictly above new node's layer
        if old_max_layer > layer {
            for lc in ((layer + 1)..=old_max_layer).rev() {
                let (closest, _) = self.search_layer(query, &[current_entry], 1, lc, bank);
                if !closest.is_empty() {
                    current_entry = closest[0];
                }
            }
        }

        // 2. Search & connect from min(layer, old_max_layer) down to 0
        let start_layer = layer.min(old_max_layer);
        for lc in (0..=start_layer).rev() {
            let (closest, _) =
                self.search_layer(query, &[current_entry], self.ef_construction, lc, bank);

            self.add_bidirectional_connections(entity_idx, &closest, lc);
            self.prune_connections(entity_idx, lc, bank);

            if !closest.is_empty() {
                current_entry = closest[0];
            }
        }

        // 3. Update global entry point if this node is higher
        if layer > self.max_layer {
            self.max_layer = layer;
            self.entry_point = entity_idx;
        }
    }

    /// Search a single layer for ef nearest neighbors.
    /// Returns (entity_indices, distances) sorted by distance ascending (best first).
    fn search_layer(
        &self,
        query: &[f32],
        entry_points: &[usize],
        ef: usize,
        layer: usize,
        bank: &EntityBank,
    ) -> (Vec<usize>, Vec<f32>) {
        let mut visited = vec![false; self.nodes.len()];
        let mut candidates = BinaryHeap::new(); // min-heap by dist
        let mut results = BinaryHeap::new(); // max-heap by dist

        for &ep in entry_points {
            if ep < self.nodes.len() && !visited[ep] {
                visited[ep] = true;
                let dist = 1.0 - cosine_similarity(query, bank.get(ep));
                let st = SearchState {
                    entity_idx: ep,
                    dist,
                };
                candidates.push(Reverse(st));
                results.push(st);
            }
        }

        while let Some(Reverse(current)) = candidates.pop() {
            if results.len() >= ef && current.dist > results.peek().unwrap().dist {
                break;
            }

            if layer < self.nodes[current.entity_idx].connections.len() {
                for &neighbor in &self.nodes[current.entity_idx].connections[layer] {
                    if neighbor < self.nodes.len() && !visited[neighbor] {
                        visited[neighbor] = true;
                        let dist = 1.0 - cosine_similarity(query, bank.get(neighbor));
                        if results.len() < ef || dist < results.peek().unwrap().dist {
                            let st = SearchState {
                                entity_idx: neighbor,
                                dist,
                            };
                            candidates.push(Reverse(st));
                            results.push(st);
                            if results.len() > ef {
                                results.pop();
                            }
                        }
                    }
                }
            }
        }

        let mut top_entities = Vec::with_capacity(results.len());
        let mut top_dists = Vec::with_capacity(results.len());
        while let Some(state) = results.pop() {
            top_entities.push(state.entity_idx);
            top_dists.push(state.dist);
        }
        top_entities.reverse();
        top_dists.reverse();

        (top_entities, top_dists)
    }

    fn add_bidirectional_connections(
        &mut self,
        entity_idx: usize,
        neighbors: &[usize],
        layer: usize,
    ) {
        let max_connections = if layer == 0 { self.m_max0 } else { self.m };

        for &neighbor in neighbors.iter().take(max_connections) {
            if neighbor == entity_idx || neighbor >= self.nodes.len() {
                continue;
            }
            if layer < self.nodes[entity_idx].connections.len()
                && !self.nodes[entity_idx].connections[layer].contains(&neighbor)
            {
                self.nodes[entity_idx].connections[layer].push(neighbor);
            }
            if layer < self.nodes[neighbor].connections.len()
                && !self.nodes[neighbor].connections[layer].contains(&entity_idx)
            {
                self.nodes[neighbor].connections[layer].push(entity_idx);
            }
        }
    }

    fn prune_connections(&mut self, entity_idx: usize, layer: usize, bank: &EntityBank) {
        let max_connections = if layer == 0 { self.m_max0 } else { self.m };

        if layer < self.nodes[entity_idx].connections.len()
            && self.nodes[entity_idx].connections[layer].len() > max_connections
        {
            self.nodes[entity_idx].connections[layer].truncate(max_connections);
        }

        let neighbors: Vec<usize> = self.nodes[entity_idx].connections[layer].clone();
        for &neighbor in &neighbors {
            if neighbor < self.nodes.len()
                && layer < self.nodes[neighbor].connections.len()
                && self.nodes[neighbor].connections[layer].len() > max_connections
            {
                // Fixed: sort by distance to `neighbor` itself, NOT `entity_idx`
                let neighbor_vec = bank.get(neighbor);
                let mut conn_dists: Vec<(usize, f32)> = self.nodes[neighbor].connections[layer]
                    .iter()
                    .map(|&conn| {
                        let dist = 1.0 - cosine_similarity(neighbor_vec, bank.get(conn));
                        (conn, dist)
                    })
                    .collect();
                conn_dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
                self.nodes[neighbor].connections[layer] = conn_dists
                    .into_iter()
                    .take(max_connections)
                    .map(|(c, _)| c)
                    .collect();
            }
        }
    }

    /// Search for the nearest neighbor to query.
    /// Returns (entity_idx, cosine_similarity).
    pub fn search(&self, query: &[f32], bank: &EntityBank) -> (usize, f32) {
        if self.nodes.is_empty() {
            return (0, 0.0);
        }

        let mut current_entry = self.entry_point;

        for lc in (1..=self.max_layer).rev() {
            let (closest, _) = self.search_layer(query, &[current_entry], 1, lc, bank);
            if !closest.is_empty() {
                current_entry = closest[0];
            }
        }

        let (closest, dists) = self.search_layer(query, &[current_entry], self.ef_search, 0, bank);

        if closest.is_empty() {
            (0, 0.0)
        } else {
            (closest[0], 1.0 - dists[0])
        }
    }

    /// Get memory usage in KB.
    pub fn size_kb(&self) -> f64 {
        let mut total = 0usize;
        for node in &self.nodes {
            total += std::mem::size_of_val(node);
            for conn in &node.connections {
                total += conn.capacity() * std::mem::size_of::<usize>();
            }
        }
        total as f64 / 1024.0
    }
}

/// Compute cosine similarity (dot product of L2-normalized vectors) with runtime AVX2.
#[inline]
fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return unsafe { cosine_similarity_avx2(a, b) };
        }
    }
    cosine_similarity_scalar(a, b)
}

#[inline]
fn cosine_similarity_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn cosine_similarity_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let len = a.len().min(b.len());
    let chunks = len / 8;
    let mut acc = _mm256_setzero_ps();

    for i in 0..chunks {
        let idx = i * 8;
        let va = _mm256_loadu_ps(a.as_ptr().add(idx));
        let vb = _mm256_loadu_ps(b.as_ptr().add(idx));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
    }

    // Horizontal sum
    let low = _mm256_castps256_ps128(acc);
    let high = _mm256_extractf128_ps(acc, 1);
    let sum128 = _mm_add_ps(low, high);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));

    for i in (chunks * 8)..len {
        total += *a.get_unchecked(i) * *b.get_unchecked(i);
    }

    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bank::EntityBank;

    #[test]
    fn test_hnsw_build_and_search() {
        let bank = EntityBank::load("test_bank.bin");
        let mut hnsw = HnswIndex::new(16, 200, 64);
        hnsw.build(&bank);

        for _ in 0..10 {
            let mut query = vec![0.0f32; 128];
            for i in 0..128 {
                query[i] = (i as f32 * 0.01).sin();
            }
            let norm = query.iter().map(|x| x * x).sum::<f32>().sqrt();
            for x in &mut query {
                *x /= norm;
            }
            let (idx, sim) = hnsw.search(&query, &bank);
            assert!(idx < 2000, "Index out of bounds: {}", idx);
            assert!((-1.01..=1.01).contains(&sim), "Invalid similarity: {}", sim);
        }
    }

    #[test]
    fn test_hnsw_vs_avx2_brute_force() {
        let bank = EntityBank::load("test_bank.bin");
        let mut hnsw = HnswIndex::new(16, 200, 64);
        hnsw.build(&bank);

        let mut matches = 0;
        for trial in 0..100 {
            let mut query = vec![0.0f32; 128];
            for i in 0..128 {
                query[i] = ((i + trial * 10) as f32 * 0.01).sin();
            }
            let norm = query.iter().map(|x| x * x).sum::<f32>().sqrt();
            for x in &mut query {
                *x /= norm;
            }

            let (hnsw_idx, _) = hnsw.search(&query, &bank);
            let brute_idx = bank.nearest_avx2(&query);
            if hnsw_idx == brute_idx {
                matches += 1;
            }
        }

        println!("HNSW vs AVX2 brute-force recall: {}/100 = {:.1}%", matches, matches as f32);
        assert!(matches >= 99, "HNSW vs AVX2 recall too low: {}/100", matches);
    }
}

use crate::io_formats::EntityBank as IoEntityBank;

/// Entity bank with brute-force cosine nearest neighbor search.
/// All vectors are assumed to be L2-normalized.
/// This wraps the IoEntityBank and adds search functionality.
pub struct EntityBank {
    inner: IoEntityBank,
}

impl EntityBank {
    /// Load from binary file.
    pub fn load(path: &str) -> Self {
        Self { inner: IoEntityBank::load(path) }
    }

    /// Create from pre-loaded vectors.
    #[allow(dead_code)]
    pub fn new(vectors: Vec<Vec<f32>>) -> Self {
        Self { inner: IoEntityBank::new(vectors) }
    }

    /// Get entity vector by index.
    #[inline]
    pub fn get(&self, idx: usize) -> &[f32] {
        self.inner.get(idx)
    }

    /// Get dimension.
    pub fn dim(&self) -> usize {
        self.inner.dim
    }

    /// Get number of entities.
    pub fn num_entities(&self) -> usize {
        self.inner.num_entities
    }

    /// Brute-force cosine nearest neighbor (dot product since vectors are L2-normalized).
    /// Returns the index of the nearest entity.
    pub fn nearest(&self, query: &[f32]) -> usize {
        self.nearest_impl(query, Self::dot_product_scalar)
    }

    /// Brute-force AVX2 cosine nearest neighbor.
    /// Returns the index of the nearest entity.
    #[cfg(target_arch = "x86_64")]
    pub fn nearest_avx2(&self, query: &[f32]) -> usize {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") && self.inner.dim % 8 == 0 {
            self.nearest_impl(query, |a, b| unsafe { Self::dot_product_avx2(a, b) })
        } else {
            self.nearest(query)
        }
    }

    /// Brute-force AVX2 cosine nearest neighbor with margin.
    /// Returns (top1_idx, top1_sim, margin) where margin = top1_sim - top2_sim.
    /// Computed in a single AVX2 pass with zero extra allocations.
    #[cfg(target_arch = "x86_64")]
    pub fn nearest_avx2_with_margin(&self, query: &[f32]) -> (usize, f32, f32) {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") && self.inner.dim % 8 == 0 {
            self.nearest_with_margin_impl(query, |a, b| unsafe { Self::dot_product_avx2(a, b) })
        } else {
            // Fallback to scalar with margin
            let (idx, sim) = self.nearest_with_margin_scalar(query);
            (idx, sim.0, sim.1)
        }
    }

    /// Generic nearest neighbor with margin using provided dot product function.
    /// Returns (top1_idx, top1_sim, top2_sim).
    fn nearest_with_margin_impl<F>(&self, query: &[f32], dot_fn: F) -> (usize, f32, f32)
    where
        F: Fn(&[f32], &[f32]) -> f32,
    {
        let mut best_sim = f32::NEG_INFINITY;
        let mut second_best_sim = f32::NEG_INFINITY;
        let mut best_entity = 0usize;

        for (e, entity_vec) in self.inner.vectors.iter().enumerate() {
            let sim = dot_fn(query, entity_vec);
            if sim > best_sim {
                second_best_sim = best_sim;
                best_sim = sim;
                best_entity = e;
            } else if sim > second_best_sim {
                second_best_sim = sim;
            }
        }

        let margin = best_sim - second_best_sim;
        (best_entity, best_sim, margin)
    }

    /// Scalar nearest neighbor with margin.
    /// Returns (top1_idx, (top1_sim, top2_sim)).
    fn nearest_with_margin_scalar(&self, query: &[f32]) -> (usize, (f32, f32)) {
        let mut best_sim = f32::NEG_INFINITY;
        let mut second_best_sim = f32::NEG_INFINITY;
        let mut best_entity = 0usize;

        for (e, entity_vec) in self.inner.vectors.iter().enumerate() {
            let sim = Self::dot_product_scalar(query, entity_vec);
            if sim > best_sim {
                second_best_sim = best_sim;
                best_sim = sim;
                best_entity = e;
            } else if sim > second_best_sim {
                second_best_sim = sim;
            }
        }

        (best_entity, (best_sim, second_best_sim))
    }

    /// Generic nearest neighbor using provided dot product function.
    fn nearest_impl<F>(&self, query: &[f32], dot_fn: F) -> usize
    where
        F: Fn(&[f32], &[f32]) -> f32,
    {
        let mut best_sim = f32::NEG_INFINITY;
        let mut best_entity = 0usize;

        for (e, entity_vec) in self.inner.vectors.iter().enumerate() {
            let sim = dot_fn(query, entity_vec);
            if sim > best_sim {
                best_sim = sim;
                best_entity = e;
            }
        }

        best_entity
    }

    /// Scalar dot product (fallback).
    #[inline]
    fn dot_product_scalar(a: &[f32], b: &[f32]) -> f32 {
        let mut sum = 0.0f32;
        for (x, y) in a.iter().zip(b.iter()) {
            sum += x * y;
        }
        sum
    }

    /// AVX2 FMA dot product.
    /// Requires: target_arch = "x86_64", avx2 feature, fma feature, dim % 8 == 0.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_product_avx2(a: &[f32], b: &[f32]) -> f32 {
        use std::arch::x86_64::*;

        let mut sum = _mm256_setzero_ps();
        let dim = a.len();
        let chunks = dim / 8;

        for chunk in 0..chunks {
            let offset = chunk * 8;
            let a_vec = _mm256_loadu_ps(a[offset..].as_ptr());
            let b_vec = _mm256_loadu_ps(b[offset..].as_ptr());
            sum = _mm256_fmadd_ps(a_vec, b_vec, sum);
        }

        // Horizontal sum
        let hi = _mm256_extractf128_ps(sum, 1);
        let lo = _mm256_castps256_ps128(sum);
        let sum128 = _mm_add_ps(lo, hi);
        
        let shuf = _mm_shuffle_ps(sum128, sum128, 0xB1);
        let sum64 = _mm_add_ps(sum128, shuf);
        
        let shuf2 = _mm_shuffle_ps(sum64, sum64, 0x4E);
        let sum32 = _mm_add_ps(sum64, shuf2);
        
        _mm_cvtss_f32(sum32)
    }

    /// Top-k cosine nearest neighbors with similarity scores.
    #[allow(dead_code)]
    pub fn topk(&self, query: &[f32], k: usize) -> Vec<(usize, f32)> {
        let mut sims: Vec<(usize, f32)> = Vec::with_capacity(self.inner.vectors.len());
        for (e, entity_vec) in self.inner.vectors.iter().enumerate() {
            let mut sim = 0.0f32;
            for (a, b) in query.iter().zip(entity_vec.iter()) {
                sim += a * b;
            }
            sims.push((e, sim));
        }
        sims.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        sims.truncate(k);
        sims
    }

    /// Total memory footprint in KB.
    pub fn size_kb(&self) -> f64 {
        self.inner.size_kb()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io_formats::EntityBank as IoEntityBank;

    #[test]
    fn test_avx2_dot_product_matches_scalar() {
        let bank = IoEntityBank::load("test_bank.bin");
        let dim = bank.dim;
        
        // Test with random query vectors
        let mut query = vec![0.0f32; dim];
        for i in 0..dim {
            query[i] = (i as f32 * 0.01).sin();
        }
        
        // Normalize
        let mut sum_sq = 0.0f32;
        for &x in query.iter() {
            sum_sq += x * x;
        }
        let norm = sum_sq.sqrt();
        if norm > 0.0 {
            for x in query.iter_mut() {
                *x /= norm;
            }
        }

        // Test scalar
        let scalar_result = EntityBank::dot_product_scalar(&query, bank.get(0));
        
        // Test AVX2 if available
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") && dim % 8 == 0 {
                let avx2_result = unsafe { EntityBank::dot_product_avx2(&query, bank.get(0)) };
                let diff = (scalar_result - avx2_result).abs();
                assert!(diff < 1e-5, "AVX2 dot product mismatch: scalar={}, avx2={}, diff={}", scalar_result, avx2_result, diff);
            }
        }
    }

    #[test]
    fn test_nearest_avx2_matches_scalar() {
        let bank = EntityBank::load("test_bank.bin");
        
        // Test with random query vectors
        let mut query = vec![0.0f32; 128];
        for i in 0..128 {
            query[i] = (i as f32 * 0.01).sin();
        }
        
        // Normalize
        let mut sum_sq = 0.0f32;
        for &x in query.iter() {
            sum_sq += x * x;
        }
        let norm = sum_sq.sqrt();
        if norm > 0.0 {
            for x in query.iter_mut() {
                *x /= norm;
            }
        }

        let scalar_result = bank.nearest(&query);
        
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                let avx2_result = bank.nearest_avx2(&query);
                assert_eq!(scalar_result, avx2_result, "AVX2 nearest mismatch: scalar={}, avx2={}", scalar_result, avx2_result);
            }
        }
    }

    #[test]
    fn test_nearest_avx2_with_margin_matches_nearest_avx2() {
        let bank = EntityBank::load("test_bank.bin");

        // Build several L2-normalized query vectors
        for seed in 0..8usize {
            let mut query = vec![0.0f32; 128];
            for i in 0..128 {
                query[i] = ((i as f32 * 0.01) + seed as f32 * 0.37).sin();
            }
            let mut sum_sq = 0.0f32;
            for &x in query.iter() {
                sum_sq += x * x;
            }
            let norm = sum_sq.sqrt();
            if norm > 0.0 {
                for x in query.iter_mut() {
                    *x /= norm;
                }
            }

            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                    let top1 = bank.nearest_avx2(&query);
                    let (margin_idx, top1_sim, margin) = bank.nearest_avx2_with_margin(&query);

                    // Top-1 must match nearest_avx2
                    assert_eq!(
                        top1, margin_idx,
                        "with_margin top-1 mismatch: nearest={}, with_margin={}",
                        top1, margin_idx
                    );
                    // Margin must be non-negative and finite
                    assert!(margin.is_finite() && margin >= 0.0, "invalid margin {}", margin);
                    // top1_sim must be finite
                    assert!(top1_sim.is_finite(), "invalid top1_sim {}", top1_sim);
                    // The top-1 similarity should equal the dot product with that entity
                    let expected_sim = unsafe { EntityBank::dot_product_avx2(&query, bank.get(top1)) };
                    assert!(
                        (top1_sim - expected_sim).abs() < 1e-5,
                        "top1_sim {} != dot {}",
                        top1_sim,
                        expected_sim
                    );
                }
            }
        }
    }
}
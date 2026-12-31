/// Int8 matrix-vector multiplication and L2 normalization.
/// Keeps weights as i8 in memory, accumulates in f32, applies per-row fp16 scales.

/// Int8 matrix-vector multiply: y = scale * (W_i8 @ x)
/// - `weights`: dim * dim row-major i8 values
/// - `scales`: dim fp32 scales (converted from fp16 at load time)
/// - `state`: dim f32 input vector
/// - Returns: dim f32 output vector
#[inline]
pub fn int8_mat_vec(weights: &[i8], scales: &[f32], state: &[f32], dim: usize) -> Vec<f32> {
    // Try AVX2 path if available and dim is multiple of 8
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && dim % 8 == 0 {
            return unsafe { int8_mat_vec_avx2(weights, scales, state, dim) };
        }
    }

    // Scalar fallback
    int8_mat_vec_scalar(weights, scales, state, dim)
}

/// Int8 matrix-vector multiply into a pre-allocated output buffer (zero heap allocation).
/// - `weights`: dim * dim row-major i8 values
/// - `scales`: dim fp32 scales (converted from fp16 at load time)
/// - `input`: dim f32 input vector
/// - `output`: dim f32 output buffer (must be pre-allocated, len >= dim)
/// - `dim`: dimension
#[inline]
pub fn int8_mat_vec_into(weights: &[i8], scales: &[f32], input: &[f32], output: &mut [f32], dim: usize) {
    // Try AVX2 path if available and dim is multiple of 8
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && dim % 8 == 0 {
            unsafe { int8_mat_vec_avx2_into(weights, scales, input, output, dim) };
            return;
        }
    }

    // Scalar fallback
    int8_mat_vec_scalar_into(weights, scales, input, output, dim);
}

/// Scalar implementation (fallback and for testing).
fn int8_mat_vec_scalar(weights: &[i8], scales: &[f32], state: &[f32], dim: usize) -> Vec<f32> {
    let mut output = vec![0.0f32; dim];

    for i in 0..dim {
        let row_offset = i * dim;
        let scale = scales[i];
        let mut acc: f32 = 0.0;

        for j in 0..dim {
            acc += weights[row_offset + j] as f32 * state[j];
        }

        output[i] = scale * acc;
    }

    output
}

/// Scalar implementation into a pre-allocated output buffer (zero heap allocation).
fn int8_mat_vec_scalar_into(weights: &[i8], scales: &[f32], input: &[f32], output: &mut [f32], dim: usize) {
    for i in 0..dim {
        let row_offset = i * dim;
        let scale = scales[i];
        let mut acc: f32 = 0.0;

        for j in 0..dim {
            acc += weights[row_offset + j] as f32 * input[j];
        }

        output[i] = scale * acc;
    }
}

/// In-place L2 normalization of a vector.
pub fn l2_normalize(v: &mut [f32]) {
    let mut sum_sq = 0.0f32;
    for &x in v.iter() {
        sum_sq += x * x;
    }
    let norm = sum_sq.sqrt();
    if norm > 0.0 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

/// Normalize and return a new vector (avoids clone when caller owns the vec).
#[allow(dead_code)]
pub fn normalize_clone(v: &[f32]) -> Vec<f32> {
    let mut out = v.to_vec();
    l2_normalize(&mut out);
    out
}

/// AVX2-accelerated int8 matrix-vector multiply.
/// Processes 8 elements per iteration using 256-bit registers.
/// Requires: target_arch = "x86_64", avx2 feature, dim % 8 == 0.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn int8_mat_vec_avx2(weights: &[i8], scales: &[f32], state: &[f32], dim: usize) -> Vec<f32> {
    use std::arch::x86_64::*;

    let mut output = vec![0.0f32; dim];

    for i in 0..dim {
        let row_offset = i * dim;
        let scale = scales[i];

        // Initialize accumulator to zero
        let mut acc = _mm256_setzero_ps();

        // Process 8 elements at a time (256 bits = 8 f32)
        let chunks = dim / 8;
        for chunk in 0..chunks {
            let w_offset = row_offset + chunk * 8;
            let s_offset = chunk * 8;

            // Load 8 i8 weights and convert to 8 f32
            // Create a 128-bit value with 8 i8 in lower 8 bytes, zeros in upper 8 bytes
            let mut w_i8_bytes = [0u8; 16];
            for k in 0..8 {
                w_i8_bytes[k] = weights[w_offset + k] as u8;
            }
            let w_i8_128 = _mm_loadu_si128(w_i8_bytes.as_ptr() as *const __m128i);
            
            // Convert 8 i8 -> 8 i32 -> 8 f32
            let w_i32 = _mm256_cvtepi8_epi32(w_i8_128);
            let w_f32 = _mm256_cvtepi32_ps(w_i32);

            // Load 8 f32 state values
            let s_f32 = _mm256_loadu_ps(state[s_offset..].as_ptr());

            // Multiply-add: acc += w * s
            acc = _mm256_fmadd_ps(w_f32, s_f32, acc);
        }

        // Horizontal sum of the 8 f32 values in acc
        let sum = horizontal_sum_avx2(acc);
        output[i] = scale * sum;
    }

    output
}

/// AVX2-accelerated int8 matrix-vector multiply into a pre-allocated output buffer (zero heap allocation).
/// Processes 8 elements per iteration using 256-bit registers.
/// Requires: target_arch = "x86_64", avx2 feature, dim % 8 == 0.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn int8_mat_vec_avx2_into(weights: &[i8], scales: &[f32], input: &[f32], output: &mut [f32], dim: usize) {
    use std::arch::x86_64::*;

    for i in 0..dim {
        let row_offset = i * dim;
        let scale = scales[i];

        // Initialize accumulator to zero
        let mut acc = _mm256_setzero_ps();

        // Process 8 elements at a time (256 bits = 8 f32)
        let chunks = dim / 8;
        for chunk in 0..chunks {
            let w_offset = row_offset + chunk * 8;
            let s_offset = chunk * 8;

            // Load 8 i8 weights and convert to 8 f32
            // Create a 128-bit value with 8 i8 in lower 8 bytes, zeros in upper 8 bytes
            let mut w_i8_bytes = [0u8; 16];
            for k in 0..8 {
                w_i8_bytes[k] = weights[w_offset + k] as u8;
            }
            let w_i8_128 = _mm_loadu_si128(w_i8_bytes.as_ptr() as *const __m128i);

            // Convert 8 i8 -> 8 i32 -> 8 f32
            let w_i32 = _mm256_cvtepi8_epi32(w_i8_128);
            let w_f32 = _mm256_cvtepi32_ps(w_i32);

            // Load 8 f32 input values
            let s_f32 = _mm256_loadu_ps(input[s_offset..].as_ptr());

            // Multiply-add: acc += w * s
            acc = _mm256_fmadd_ps(w_f32, s_f32, acc);
        }

        // Horizontal sum of the 8 f32 values in acc
        let sum = horizontal_sum_avx2(acc);
        output[i] = scale * sum;
    }
}

/// Horizontal sum of 8 f32 values in a __m256 register.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn horizontal_sum_avx2(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;

    // Extract the two 128-bit halves
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    
    // Add pairs: sum128 = [a+b, c+d, e+f, g+h]
    // Shuffle to get [e+f, g+h, a+b, c+d] and add
    let shuf = _mm_shuffle_ps(sum128, sum128, 0xB1); // _MM_SHUFFLE(2, 3, 0, 1)
    let sum64 = _mm_add_ps(sum128, shuf);
    
    // sum64 = [a+b+e+f, c+d+g+h, a+b+e+f, c+d+g+h]
    // Shuffle to get [c+d+g+h, a+b+e+f, c+d+g+h, a+b+e+f] and add
    let shuf2 = _mm_shuffle_ps(sum64, sum64, 0x4E); // _MM_SHUFFLE(1, 0, 3, 2)
    let sum32 = _mm_add_ps(sum64, shuf2);
    
    // Extract the single value (all 4 lanes now have the total sum)
    _mm_cvtss_f32(sum32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io_formats::{Int8Relation, GoldenQuery};
    use crate::engine::InferenceEngine;

    #[test]
    fn test_avx2_matches_scalar() {
        // Load all relations
        let (relations, _, _dim) = Int8Relation::load_all("weights_int8.bin");
        // assert_eq!(dim, 128);

        // Test with random state vectors
        let mut state = vec![0.0f32; 128];
        for i in 0..128 {
            state[i] = (i as f32 * 0.01).sin();
        }
        l2_normalize(&mut state);

        for (rel_idx, rel) in relations.iter().enumerate() {
            // Scalar result
            let scalar_result = int8_mat_vec_scalar(&rel.weights, &rel.scales, &state, 128);
            
            // AVX2 result (if available)
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    let avx2_result = unsafe { int8_mat_vec_avx2(&rel.weights, &rel.scales, &state, 128) };
                    
                    // Compare within 1e-5 tolerance
                    let mut max_diff = 0.0f32;
                    for (idx, (s, a)) in scalar_result.iter().zip(avx2_result.iter()).enumerate() {
                        let diff = (s - a).abs();
                        if diff > max_diff {
                            max_diff = diff;
                        }
                        if diff > 1e-5 {
                            println!("Relation {} Row {}: scalar={}, avx2={}, diff={}", rel_idx, idx, s, a, diff);
                        }
                    }
                    println!("Relation {} max diff: {}", rel_idx, max_diff);
                    assert!(max_diff < 1e-5, "AVX2 max diff {} >= 1e-5", max_diff);
                }
            }
        }
    }

    #[test]
    fn test_full_chain_parity() {
        let (relations, _, _dim) = Int8Relation::load_all("weights_int8.bin");
        let bank = crate::bank::EntityBank::load("test_bank.bin");
        let (queries, _, _) = GoldenQuery::load_all("golden_queries.bin");

        let engine = InferenceEngine::new(relations, bank);
        let results = engine.run_all(&queries);

        assert_eq!(results.overall_parity(), 100.0, "Hop 1–8 parity must be 100%");
    }
}
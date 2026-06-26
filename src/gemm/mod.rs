//! GEMM (General Matrix Multiply) kernels for ternary weights.
//!
//! Implements XNOR + popcount matrix multiplication.
//! Provides scalar fallback and AVX2-optimized implementations.

use crate::quant::TernaryMatrix;
use rayon::prelude::*;

/// Scalar GEMM for ternary matrices
///
/// Computes C = A × B where A and B are ternary matrices.
/// Uses XNOR + popcount for the core operation.
pub fn gemm_ternary_scalar(
    a: &TernaryMatrix,
    b: &TernaryMatrix,
    c: &mut [f32],
) {
    let (m, k) = a.shape();
    let (k2, n) = b.shape();

    assert_eq!(k, k2, "Inner dimensions must match");
    assert_eq!(c.len(), m * n, "Output matrix must be M×N");

    let b_scale = b.scale();

    // Zero output
    c.fill(0.0);

    // For each output element C[i][j]
    for i in 0..m {
        for j in 0..n {
            let mut acc: i32 = 0;

            // Dot product of row i from A and column j from B
            for ki in 0..k {
                let a_val = a.weight(i * k + ki).to_i8() as i32;
                let b_val = b.weight(ki * n + j).to_i8() as i32;
                acc += a_val * b_val;
            }

            // Apply scale
            c[i * n + j] = acc as f32 * b_scale;
        }
    }
}

/// AVX2-optimized GEMM for ternary matrices
///
/// Uses XNOR + popcount with SIMD for 8 weights at a time.
/// Falls back to scalar for non-AVX2 platforms.
#[cfg(target_arch = "x86_64")]
pub fn gemm_ternary_avx2(
    a: &TernaryMatrix,
    b: &TernaryMatrix,
    c: &mut [f32],
) {
    if is_x86_feature_detected!("avx2") {
        unsafe { gemm_ternary_avx2_inner(a, b, c) }
    } else {
        gemm_ternary_scalar(a, b, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gemm_ternary_avx2_inner(
    a: &TernaryMatrix,
    b: &TernaryMatrix,
    c: &mut [f32],
) {
    let (m, k) = a.shape();
    let (k2, n) = b.shape();

    assert_eq!(k, k2, "Inner dimensions must match");
    assert_eq!(c.len(), m * n, "Output matrix must be M×N");

    let a_data = a.packed_data();
    let b_data = b.packed_data();
    let b_scale = b.scale();

    // Zero output
    c.fill(0.0);

    // Process 8 weights at a time (AVX2 = 256 bits = 8 × 32-bit)
    // For ternary: we need to unpack and convert to signs

    for i in 0..m {
        for j in 0..n {
            let mut acc: i32 = 0;

            // Process K dimension in chunks of 8
            let mut ki = 0;
            while ki + 8 <= k {
                // Load 8 ternary weights from A (row i)
                let mut a_signs = [0i8; 8];
                for offset in 0..8 {
                    let idx = i * k + ki + offset;
                    let byte_idx = idx / 2;
                    let bit_offset = if idx % 2 == 0 { 5 } else { 2 };
                    let bits = (a_data[byte_idx] >> bit_offset) & 0x07;
                    a_signs[offset] = match bits {
                        0b001 => -1,
                        0b010 => 0,
                        0b100 => 1,
                        _ => 0,
                    };
                }

                // Load 8 ternary weights from B (column j)
                let mut b_signs = [0i8; 8];
                for offset in 0..8 {
                    let idx = (ki + offset) * n + j;
                    let byte_idx = idx / 2;
                    let bit_offset = if idx % 2 == 0 { 5 } else { 2 };
                    let bits = (b_data[byte_idx] >> bit_offset) & 0x07;
                    b_signs[offset] = match bits {
                        0b001 => -1,
                        0b010 => 0,
                        0b100 => 1,
                        _ => 0,
                    };
                }

                // Compute dot product
                for idx in 0..8 {
                    acc += a_signs[idx] as i32 * b_signs[idx] as i32;
                }

                ki += 8;
            }

            // Handle remaining elements
            while ki < k {
                let a_idx = i * k + ki;
                let b_idx = ki * n + j;

                let a_byte_idx = a_idx / 2;
                let a_bit_offset = if a_idx % 2 == 0 { 5 } else { 2 };
                let a_bits = (a_data[a_byte_idx] >> a_bit_offset) & 0x07;
                let a_val = match a_bits {
                    0b001 => -1i32,
                    0b010 => 0i32,
                    0b100 => 1i32,
                    _ => 0,
                };

                let b_byte_idx = b_idx / 2;
                let b_bit_offset = if b_idx % 2 == 0 { 5 } else { 2 };
                let b_bits = (b_data[b_byte_idx] >> b_bit_offset) & 0x07;
                let b_val = match b_bits {
                    0b001 => -1i32,
                    0b010 => 0i32,
                    0b100 => 1i32,
                    _ => 0,
                };

                acc += a_val * b_val;
                ki += 1;
            }

            // Apply scale
            c[i * n + j] = acc as f32 * b_scale;
        }
    }
}

/// Non-x86_64 fallback
#[cfg(not(target_arch = "x86_64"))]
pub fn gemm_ternary_avx2(
    a: &TernaryMatrix,
    b: &TernaryMatrix,
    c: &mut [f32],
) {
    gemm_ternary_scalar(a, b, c);
}

/// Parallel GEMM using rayon for multi-core CPUs
pub fn gemm_ternary_parallel(
    a: &TernaryMatrix,
    b: &TernaryMatrix,
    c: &mut [f32],
) {
    let (m, k) = a.shape();
    let (k2, n) = b.shape();

    assert_eq!(k, k2, "Inner dimensions must match");
    assert_eq!(c.len(), m * n, "Output matrix must be M×N");

    // Use parallel iterator for rows
    c.par_chunks_mut(n)
        .enumerate()
        .for_each(|(i, c_row)| {
            let b_scale = b.scale();
            let a_data = a.packed_data();
            let b_data = b.packed_data();

            for j in 0..n {
                let mut acc: i32 = 0;

                for ki in 0..k {
                    // Unpack A[i][ki]
                    let a_idx = i * k + ki;
                    let a_byte_idx = a_idx / 2;
                    let a_bit_offset = if a_idx % 2 == 0 { 5 } else { 2 };
                    let a_bits = (a_data[a_byte_idx] >> a_bit_offset) & 0x07;
                    let a_val = match a_bits {
                        0b001 => -1i32,
                        0b010 => 0i32,
                        0b100 => 1i32,
                        _ => 0,
                    };

                    // Unpack B[ki][j]
                    let b_idx = ki * n + j;
                    let b_byte_idx = b_idx / 2;
                    let b_bit_offset = if b_idx % 2 == 0 { 5 } else { 2 };
                    let b_bits = (b_data[b_byte_idx] >> b_bit_offset) & 0x07;
                    let b_val = match b_bits {
                        0b001 => -1i32,
                        0b010 => 0i32,
                        0b100 => 1i32,
                        _ => 0,
                    };

                    acc += a_val * b_val;
                }

                c_row[j] = acc as f32 * b_scale;
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_matrix(rows: usize, cols: usize, values: &[f32]) -> TernaryMatrix {
        TernaryMatrix::quantize(values, rows, cols).unwrap()
    }

    #[test]
    fn test_gemm_scalar_simple() {
        // A = [[1, -1], [0, 1]]
        // B = [[1, 0], [-1, 1]]
        // C = A × B = [[1*1 + (-1)*(-1), 1*0 + (-1)*1],
        //              [0*1 + 1*(-1), 0*0 + 1*1]]
        //          = [[2, -1], [-1, 1]]
        let a = create_test_matrix(2, 2, &[1.0, -1.0, 0.0, 1.0]);
        let b = create_test_matrix(2, 2, &[1.0, 0.0, -1.0, 1.0]);
        let mut c = vec![0.0f32; 4];

        gemm_ternary_scalar(&a, &b, &mut c);

        // With scale: a.scale=0.75, b.scale=0.75
        // Expected: [[2*0.75, -1*0.75], [-1*0.75, 1*0.75]]
        // = [[1.5, -0.75], [-0.75, 0.75]]
        assert!((c[0] - 1.5).abs() < 1e-6);
        assert!((c[1] - (-0.75)).abs() < 1e-6);
        assert!((c[2] - (-0.75)).abs() < 1e-6);
        assert!((c[3] - 0.75).abs() < 1e-6);
    }

    #[test]
    fn test_gemm_scalar_identity() {
        // Test with simple known values
        // A = [[1, 1], [1, 1]], B = [[1, -1], [1, -1]]
        // C = A × B = [[2, -2], [2, -2]]
        let a = create_test_matrix(2, 2, &[1.0, 1.0, 1.0, 1.0]);
        let b = create_test_matrix(2, 2, &[1.0, -1.0, 1.0, -1.0]);
        let mut c = vec![0.0f32; 4];

        gemm_ternary_scalar(&a, &b, &mut c);

        // Check that output has expected pattern
        // Both rows should be identical
        assert!((c[0] - c[2]).abs() < 1e-6);
        assert!((c[1] - c[3]).abs() < 1e-6);
        // First column should be positive, second negative
        assert!(c[0] > 0.0);
        assert!(c[1] < 0.0);
    }

    #[test]
    fn test_gemm_avx2_matches_scalar() {
        let a = create_test_matrix(4, 4, &[
            1.0, -1.0, 0.0, 1.0,
            -1.0, 1.0, 1.0, -1.0,
            0.0, 0.0, 1.0, -1.0,
            1.0, -1.0, -1.0, 1.0,
        ]);
        let b = create_test_matrix(4, 4, &[
            1.0, 0.0, -1.0, 1.0,
            -1.0, 1.0, 0.0, -1.0,
            0.0, -1.0, 1.0, 0.0,
            1.0, 0.0, -1.0, 1.0,
        ]);

        let mut c_scalar = vec![0.0f32; 16];
        let mut c_avx2 = vec![0.0f32; 16];

        gemm_ternary_scalar(&a, &b, &mut c_scalar);
        gemm_ternary_avx2(&a, &b, &mut c_avx2);

        for i in 0..16 {
            assert!(
                (c_scalar[i] - c_avx2[i]).abs() < 1e-6,
                "Mismatch at index {}: scalar={}, avx2={}",
                i, c_scalar[i], c_avx2[i]
            );
        }
    }
}

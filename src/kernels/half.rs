//! Matrix kernels for frozen 16-bit (`f16` / `bf16`) weights with `f32`
//! activations. Weights are widened in registers (F16C `vcvtph2ps`, or a
//! 16-bit shift for bf16), so they are read from memory at half the size of
//! `f32` and never materialised in full precision.

use std::sync::OnceLock;

use rayon::prelude::*;

use super::par::for_each_output;
use super::vector::axpy;
use crate::dtype::DType;
use crate::quant::HalfMatrix;

/// AVX2 + FMA + F16C available (detected once).
fn simd() -> bool {
    static SIMD: OnceLock<bool> = OnceLock::new();
    *SIMD.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// `Σ x[i] · w[i]` where `w` is a raw 16-bit row of `w.dtype()`.
#[inline]
pub fn dot(x: &[f32], row: &[u8], w: &HalfMatrix) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if simd() {
        // SAFETY: AVX2, FMA and F16C were verified at runtime.
        return unsafe { dot_avx2(x, row, w.dtype() == DType::BF16) };
    }
    dot_scalar(x, row, w)
}

pub fn dot_scalar(x: &[f32], row: &[u8], w: &HalfMatrix) -> f32 {
    x.iter().enumerate().map(|(i, &v)| v * w.element(row, i)).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_avx2(x: &[f32], row: &[u8], bf16: bool) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len().min(row.len() / 2);
    let load = |i: usize| -> __m256 {
        let h = _mm_loadu_si128(row.as_ptr().add(2 * i) as *const __m128i);
        if bf16 {
            _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(h)))
        } else {
            _mm256_cvtph_ps(h)
        }
    };
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    while i + 32 <= n {
        for (k, a) in acc.iter_mut().enumerate() {
            *a = _mm256_fmadd_ps(_mm256_loadu_ps(x.as_ptr().add(i + 8 * k)), load(i + 8 * k), *a);
        }
        i += 32;
    }
    while i + 8 <= n {
        acc[0] = _mm256_fmadd_ps(_mm256_loadu_ps(x.as_ptr().add(i)), load(i), acc[0]);
        i += 8;
    }
    let v = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
    let mut total = _mm_cvtss_f32(s);
    for j in i..n {
        let bits = u16::from_le_bytes([row[2 * j], row[2 * j + 1]]);
        total += x[j] * if bf16 { crate::dtype::bf16_to_f32(bits) } else { crate::dtype::f16_to_f32(bits) };
    }
    total
}

/// `y[t, j] = Σ_i x[t, i] · W[j, i]`.
pub fn matmul(x: &[f32], tokens: usize, w: &HalfMatrix, y: &mut [f32]) {
    let inp = w.cols();
    assert_eq!(x.len(), tokens * inp, "input buffer has wrong size");
    for_each_output(
        w.rows(),
        w.cols(),
        tokens,
        y,
        || (),
        |_, j, col| {
            let row = w.row(j);
            for (t, dst) in col.iter_mut().enumerate() {
                *dst = dot(&x[t * inp..(t + 1) * inp], row, w);
            }
        },
    );
}

/// `dx[t, i] += Σ_j dy[t, j] · W[j, i]` (gradient w.r.t. the input).
pub fn matmul_transposed(dy: &[f32], tokens: usize, w: &HalfMatrix, dx: &mut [f32]) {
    let (out, inp) = w.shape();
    assert_eq!(dy.len(), tokens * out);
    assert_eq!(dx.len(), tokens * inp);
    let per_task = tokens.div_ceil(rayon::current_num_threads()).max(1);
    dx.par_chunks_mut(per_task * inp).enumerate().for_each(|(c, chunk)| {
        let t0 = c * per_task;
        let mut row = vec![0.0f32; inp];
        for j in 0..out {
            w.row_f32(j, &mut row);
            for (tt, dst) in chunk.chunks_mut(inp).enumerate() {
                let g = dy[(t0 + tt) * out + j];
                if g != 0.0 {
                    axpy(g, &row, dst);
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::gemm::transpose;
    use crate::testing::{assert_close, naive_matmul, randn_vec};

    #[test]
    fn kernels_match_reference() {
        for dt in [DType::F16, DType::BF16] {
            for &(tokens, out, inp) in &[(1, 5, 7), (3, 17, 45), (2, 9, 70)] {
                let w = HalfMatrix::from_f32(&randn_vec(out * inp, 1), out, inp, dt).unwrap();
                let wf = w.to_f32();
                let x = randn_vec(tokens * inp, 2);
                let mut y = vec![0.0; tokens * out];
                matmul(&x, tokens, &w, &mut y);
                assert_close(&y, &naive_matmul(&x, &transpose(&wf, out, inp), tokens, inp, out), 1e-4);
                let row = w.row(0);
                assert!((dot(&x[..inp], row, &w) - dot_scalar(&x[..inp], row, &w)).abs() < 1e-3);
                let dy = randn_vec(tokens * out, 3);
                let mut dx = vec![0.0; tokens * inp];
                matmul_transposed(&dy, tokens, &w, &mut dx);
                assert_close(&dx, &naive_matmul(&dy, &wf, tokens, out, inp), 1e-4);
            }
        }
    }
}

//! Matrix kernels for frozen 16-bit (`f16` / `bf16`) weights with `f32`
//! activations. Weights are widened in registers (F16C `vcvtph2ps`, or a
//! 16-bit shift for bf16), so they are read from memory at half the size of
//! `f32` and never materialised in full precision. The same routines serve
//! frozen weights and the 16-bit KV cache.

use std::sync::OnceLock;

use rayon::prelude::*;

#[cfg(target_arch = "aarch64")]
use super::neon;
use super::par::for_each_output;
use super::vector;
use crate::dtype::{Half, HALF_BYTES};
use crate::quant::HalfMatrix;

/// Whether the 16-bit kernels have a SIMD implementation on this CPU:
/// x86-64 with AVX2 + FMA + F16C (detected once), or any little-endian
/// AArch64 (NEON and half conversion are baseline).
pub fn has_simd() -> bool {
    static SIMD: OnceLock<bool> = OnceLock::new();
    *SIMD.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        return std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c");
        #[cfg(target_arch = "aarch64")]
        return cfg!(target_endian = "little");
        #[allow(unreachable_code)]
        false
    })
}

/// `Σ x[i] · w[i]` over the first `x.len()` elements of `w`.
#[inline]
pub fn dot(half: Half, x: &[f32], w: &[u8]) -> f32 {
    assert!(w.len() >= x.len() * HALF_BYTES, "16-bit operand too short");
    #[cfg(target_arch = "x86_64")]
    if has_simd() {
        // SAFETY: AVX2, FMA and F16C were verified at runtime; `w` holds `x.len()` elements.
        return unsafe { dot_avx2(x, w, half == Half::BF16) };
    }
    #[cfg(target_arch = "aarch64")]
    if has_simd() {
        // SAFETY: NEON is baseline; `w` holds `x.len()` elements.
        let (sum, done) = unsafe { neon::half_dot(x, w, half == Half::BF16) };
        return sum + dot_scalar(half, &x[done..], &w[done * HALF_BYTES..]);
    }
    dot_scalar(half, x, w)
}

/// Elements widened per step of the portable path.
const SCALAR_CHUNK: usize = 64;

/// Widen the first `out.len()` elements of `w`.
fn widen(half: Half, w: &[u8], out: &mut [f32]) {
    for (o, b) in out.iter_mut().zip(w.chunks_exact(HALF_BYTES)) {
        *o = half.decode(u16::from_le_bytes([b[0], b[1]]));
    }
}

/// Portable `dot`: widen chunks into a stack buffer, then use the
/// auto-vectorised `f32` routine.
pub fn dot_scalar(half: Half, x: &[f32], w: &[u8]) -> f32 {
    let mut buf = [0.0f32; SCALAR_CHUNK];
    x.chunks(SCALAR_CHUNK)
        .zip(w.chunks(SCALAR_CHUNK * HALF_BYTES))
        .map(|(xc, wc)| {
            let b = &mut buf[..xc.len()];
            widen(half, wc, b);
            vector::dot(xc, b)
        })
        .sum()
}

/// `y[i] += a · w[i]` over the first `y.len()` elements of `w`.
#[inline]
pub fn axpy(half: Half, a: f32, w: &[u8], y: &mut [f32]) {
    widen_into::<true>(half, a, w, y)
}

/// `y[i] = a · w[i]` over the first `y.len()` elements of `w`.
#[inline]
pub fn scale(half: Half, a: f32, w: &[u8], y: &mut [f32]) {
    widen_into::<false>(half, a, w, y)
}

/// `y[i] += a · w[i]` (`ACC`) or `y[i] = a · w[i]`.
#[inline]
fn widen_into<const ACC: bool>(half: Half, a: f32, w: &[u8], y: &mut [f32]) {
    assert!(w.len() >= y.len() * HALF_BYTES, "16-bit operand too short");
    #[cfg(target_arch = "x86_64")]
    if has_simd() {
        // SAFETY: as in `dot`.
        return unsafe { axpy_avx2::<ACC>(a, w, y, half == Half::BF16) };
    }
    #[cfg(target_arch = "aarch64")]
    if has_simd() {
        // SAFETY: as in `dot`.
        let done = unsafe { neon::half_axpy::<ACC>(a, w, y, half == Half::BF16) };
        return widen_into_scalar::<ACC>(half, a, &w[done * HALF_BYTES..], &mut y[done..]);
    }
    widen_into_scalar::<ACC>(half, a, w, y)
}

/// Portable `axpy`, chunked like [`dot_scalar`].
pub fn axpy_scalar(half: Half, a: f32, w: &[u8], y: &mut [f32]) {
    widen_into_scalar::<true>(half, a, w, y)
}

/// Portable [`widen_into`].
fn widen_into_scalar<const ACC: bool>(half: Half, a: f32, w: &[u8], y: &mut [f32]) {
    for (yc, wc) in y.chunks_mut(SCALAR_CHUNK).zip(w.chunks(SCALAR_CHUNK * HALF_BYTES)) {
        if ACC {
            let mut buf = [0.0f32; SCALAR_CHUNK];
            let b = &mut buf[..yc.len()];
            widen(half, wc, b);
            vector::axpy(a, b, yc);
        } else {
            widen(half, wc, yc);
            yc.iter_mut().for_each(|y| *y *= a);
        }
    }
}

/// Load 8 little-endian 16-bit floats starting at element `i` as `f32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn load8(w: &[u8], i: usize, bf16: bool) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let h = _mm_loadu_si128(w.as_ptr().add(2 * i) as *const __m128i);
    if bf16 {
        _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(h)))
    } else {
        _mm256_cvtph_ps(h)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_avx2(x: &[f32], w: &[u8], bf16: bool) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    while i + 32 <= n {
        for (k, a) in acc.iter_mut().enumerate() {
            *a = _mm256_fmadd_ps(_mm256_loadu_ps(x.as_ptr().add(i + 8 * k)), load8(w, i + 8 * k, bf16), *a);
        }
        i += 32;
    }
    while i + 8 <= n {
        acc[0] = _mm256_fmadd_ps(_mm256_loadu_ps(x.as_ptr().add(i)), load8(w, i, bf16), acc[0]);
        i += 8;
    }
    let v = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
    let half = if bf16 { Half::BF16 } else { Half::F16 };
    _mm_cvtss_f32(s) + dot_scalar(half, &x[i..], &w[i * HALF_BYTES..])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy_avx2<const ACC: bool>(a: f32, w: &[u8], y: &mut [f32], bf16: bool) {
    use std::arch::x86_64::*;
    let n = y.len();
    let va = _mm256_set1_ps(a);
    let mut i = 0;
    while i + 8 <= n {
        let p = y.as_mut_ptr().add(i);
        let base = if ACC { _mm256_loadu_ps(p) } else { _mm256_setzero_ps() };
        _mm256_storeu_ps(p, _mm256_fmadd_ps(va, load8(w, i, bf16), base));
        i += 8;
    }
    let half = if bf16 { Half::BF16 } else { Half::F16 };
    widen_into_scalar::<ACC>(half, a, &w[i * HALF_BYTES..], &mut y[i..]);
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
                *dst = dot(w.half(), &x[t * inp..(t + 1) * inp], row);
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
        // Without SIMD, widen each row once instead of once per token.
        let mut widened = if has_simd() { Vec::new() } else { vec![0.0f32; inp] };
        for j in 0..out {
            if !widened.is_empty() {
                w.row_f32(j, &mut widened);
            }
            for (tt, dst) in chunk.chunks_mut(inp).enumerate() {
                let g = dy[(t0 + tt) * out + j];
                if g == 0.0 {
                    continue;
                }
                if widened.is_empty() {
                    axpy(w.half(), g, w.row(j), dst);
                } else {
                    vector::axpy(g, &widened, dst);
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DType;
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
                let (row, half) = (w.row(0), w.half());
                assert!((dot(half, &x[..inp], row) - dot_scalar(half, &x[..inp], row)).abs() < 1e-3);
                let (mut simd, mut scalar) = (x[..inp].to_vec(), x[..inp].to_vec());
                axpy(half, 0.7, row, &mut simd);
                axpy_scalar(half, 0.7, row, &mut scalar);
                assert_close(&simd, &scalar, 1e-5);
                // `scale` overwrites: exactly `0.7 · w` whatever `y` held.
                scale(half, 0.7, row, &mut simd);
                assert_eq!(simd, wf[..inp].iter().map(|&v| 0.7 * v).collect::<Vec<_>>());
                let dy = randn_vec(tokens * out, 3);
                let mut dx = vec![0.0; tokens * inp];
                matmul_transposed(&dy, tokens, &w, &mut dx);
                assert_close(&dx, &naive_matmul(&dy, &wf, tokens, out, inp), 1e-4);
            }
        }
    }
}

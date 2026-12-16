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
        return unsafe { dots_avx2([x], w, half == Half::BF16)[0] };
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

/// [`dot_scalar`] of empty operands: an empty float sum is `-0.0`.
#[cfg(target_arch = "x86_64")]
const EMPTY_SUM: f32 = -0.0;

/// Widen the first `out.len()` elements of `w`.
fn widen(half: Half, w: &[u8], out: &mut [f32]) {
    for (o, &b) in out.iter_mut().zip(w.as_chunks::<HALF_BYTES>().0) {
        *o = half.decode(u16::from_le_bytes(b));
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

/// Widen the first `out.len()` elements of `w` to the `f32` values they
/// stand for, bit for bit (SIMD where available).
pub fn widen_exact(half: Half, w: &[u8], out: &mut [f32]) {
    assert!(w.len() >= out.len() * HALF_BYTES, "16-bit operand too short");
    #[cfg(target_arch = "x86_64")]
    if has_simd() {
        // SAFETY: as in `dot`.
        let done = unsafe { widen_avx2(w, out, half == Half::BF16) };
        return widen(half, &w[done * HALF_BYTES..], &mut out[done..]);
    }
    #[cfg(target_arch = "aarch64")]
    if has_simd() {
        // SAFETY: as in `dot`; `1 · w` is `w` exactly, signed zeros included.
        let done = unsafe { neon::half_axpy::<false>(1.0, w, out, half == Half::BF16) };
        return widen(half, &w[done * HALF_BYTES..], &mut out[done..]);
    }
    widen(half, w, out)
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

/// `Σ x[i] · w[i]` for each of `M` vectors `x` of one length against the
/// row `w`, widening each element of `w` once for all of them. Every sum is
/// formed exactly as a lone [`dot`] forms it: four accumulators over 32-element
/// steps, then 8-element steps into the first, one reduction tree and the
/// portable tail, so it does not depend on `M` or on the other vectors.
///
/// # Safety
///
/// AVX2, FMA and F16C are available; every `x` holds `xs[0].len()` elements
/// and `w` at least as many.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
pub(crate) unsafe fn dots_avx2<const M: usize>(xs: [&[f32]; M], w: &[u8], bf16: bool) -> [f32; M] {
    use std::arch::x86_64::*;
    let n = xs[0].len();
    debug_assert!(xs.iter().all(|x| x.len() == n) && w.len() >= n * HALF_BYTES);
    let mut acc = [[_mm256_setzero_ps(); 4]; M];
    let mut i = 0;
    while i + 32 <= n {
        for k in 0..4 {
            let wk = load8(w, i + 8 * k, bf16);
            for (a, x) in acc.iter_mut().zip(xs) {
                a[k] = _mm256_fmadd_ps(_mm256_loadu_ps(x.as_ptr().add(i + 8 * k)), wk, a[k]);
            }
        }
        i += 32;
    }
    while i + 8 <= n {
        let wi = load8(w, i, bf16);
        for (a, x) in acc.iter_mut().zip(xs) {
            a[0] = _mm256_fmadd_ps(_mm256_loadu_ps(x.as_ptr().add(i)), wi, a[0]);
        }
        i += 8;
    }
    let half = if bf16 { Half::BF16 } else { Half::F16 };
    let mut sums = [0.0; M];
    for ((sum, a), x) in sums.iter_mut().zip(acc).zip(xs) {
        let v = _mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3]));
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
        // An empty tail sums to -0.0, which leaves every sum unchanged: skip
        // the call (and the spills around it) when there is none.
        let tail = if i < n { dot_scalar(half, &x[i..], &w[i * HALF_BYTES..]) } else { EMPTY_SUM };
        *sum = _mm_cvtss_f32(s) + tail;
    }
    sums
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

/// `y_h[i] += Σ_r p_h[r] · w_r[col + i]` for `i < 8·S` and the `H` outputs
/// `y_h`, over the rows `w_r` in order. Each step is the fused multiply-add of
/// [`axpy`] (`fma(p, w, y)`), so every output element goes through exactly
/// the operations of one `axpy` per row, but stays in a register across the
/// rows instead of being loaded and stored for each, and each row is widened
/// once for all outputs.
///
/// # Safety
///
/// AVX2, FMA and F16C are available; every row holds `col + 8·S` elements,
/// every `p_h` at least `rows.len()` and every `y_h` at least `8·S`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
pub(crate) unsafe fn axpy_rows_avx2<const H: usize, const S: usize>(
    rows: &[&[u8]],
    col: usize,
    ps: [&[f32]; H],
    ys: [&mut [f32]; H],
    bf16: bool,
) {
    use std::arch::x86_64::*;
    debug_assert!(rows.iter().all(|w| w.len() >= (col + 8 * S) * HALF_BYTES));
    debug_assert!(ps.iter().all(|p| p.len() >= rows.len()) && ys.iter().all(|y| y.len() >= 8 * S));
    let mut acc = [[_mm256_setzero_ps(); S]; H];
    for (a, y) in acc.iter_mut().zip(&ys) {
        for (s, a) in a.iter_mut().enumerate() {
            *a = _mm256_loadu_ps(y.as_ptr().add(8 * s));
        }
    }
    for (r, w) in rows.iter().enumerate() {
        let mut wide = [_mm256_setzero_ps(); S];
        for (s, x) in wide.iter_mut().enumerate() {
            *x = load8(w, col + 8 * s, bf16);
        }
        for (a, p) in acc.iter_mut().zip(ps) {
            let va = _mm256_set1_ps(*p.get_unchecked(r));
            for (a, &x) in a.iter_mut().zip(&wide) {
                *a = _mm256_fmadd_ps(va, x, *a);
            }
        }
    }
    for (a, y) in acc.iter().zip(ys) {
        for (s, &a) in a.iter().enumerate() {
            _mm256_storeu_ps(y.as_mut_ptr().add(8 * s), a);
        }
    }
}

/// [`widen_exact`] over whole groups of eight; returns the elements widened.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn widen_avx2(w: &[u8], out: &mut [f32], bf16: bool) -> usize {
    use std::arch::x86_64::*;
    let n = out.len() / 8 * 8;
    for i in (0..n).step_by(8) {
        _mm256_storeu_ps(out.as_mut_ptr().add(i), load8(w, i, bf16));
    }
    n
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

    /// `dot` as documented: lanes of four accumulators over 32-element steps,
    /// 8-element steps into the first, one reduction tree, the portable tail.
    #[cfg(target_arch = "x86_64")]
    fn dot_model(half: Half, x: &[f32], w: &[u8]) -> f32 {
        let n = x.len();
        let wf: Vec<f32> = (0..n).map(|i| half.get(w, i)).collect();
        let fma = |acc: &mut [f32; 8], i: usize| acc.iter_mut().enumerate().for_each(|(l, a)| *a = x[i + l].mul_add(wf[i + l], *a));
        let (mut acc, mut i) = ([[0.0f32; 8]; 4], 0);
        while i + 32 <= n {
            acc.iter_mut().enumerate().for_each(|(k, a)| fma(a, i + 8 * k));
            i += 32;
        }
        while i + 8 <= n {
            fma(&mut acc[0], i);
            i += 8;
        }
        let v: [f32; 8] = std::array::from_fn(|l| (acc[0][l] + acc[1][l]) + (acc[2][l] + acc[3][l]));
        let s: [f32; 4] = std::array::from_fn(|l| v[l] + v[l + 4]);
        ((s[0] + s[2]) + (s[1] + s[3])) + dot_scalar(half, &x[i..], &w[i * HALF_BYTES..])
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn simd_kernels_follow_the_documented_order_bit_for_bit() {
        if !has_simd() {
            return;
        }
        assert_eq!(dot_scalar(Half::F16, &[], &[]).to_bits(), EMPTY_SUM.to_bits());
        let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for half in [Half::F16, Half::BF16] {
            let bf16 = half == Half::BF16;
            for n in [3, 8, 24, 32, 40, 72, 128, 131] {
                let mut w = vec![0; 3 * n * HALF_BYTES];
                half.encode_into(&randn_vec(3 * n, n as u64), &mut w);
                let rows: Vec<&[u8]> = w.chunks(n * HALF_BYTES).collect();
                let xs = [randn_vec(n, 1), randn_vec(n, 2), randn_vec(n, 3)];
                // SAFETY: SIMD checked above; every operand holds `n` elements.
                let got = unsafe { dots_avx2([&xs[0][..], &xs[1], &xs[2]], rows[0], bf16) };
                for (g, x) in got.iter().zip(&xs) {
                    assert_eq!(g.to_bits(), dot_model(half, x, rows[0]).to_bits(), "{half:?} n={n}");
                    assert_eq!(g.to_bits(), dot(half, x, rows[0]).to_bits());
                }
                if n < 8 {
                    continue;
                }
                // Register sums over rows match one `axpy` per row and output.
                let ps = [randn_vec(3, 4), randn_vec(3, 5)];
                let (col, width) = (n / 8 * 8 - 8, 8);
                let mut want = [randn_vec(width, 6), randn_vec(width, 7)];
                let mut got = want.clone();
                for (y, p) in want.iter_mut().zip(&ps) {
                    for (r, &a) in rows.iter().zip(p) {
                        axpy(half, a, &r[col * HALF_BYTES..], y);
                    }
                }
                let [g0, g1] = &mut got;
                // SAFETY: rows hold `col + 8` elements, `ps` 3, outputs 8.
                unsafe { axpy_rows_avx2::<2, 1>(&rows, col, [&ps[0], &ps[1]], [g0, g1], bf16) };
                assert_eq!(bits(&got.concat()), bits(&want.concat()), "{half:?} n={n}");
            }
        }
    }

    #[test]
    fn widening_keeps_every_value_exactly() {
        let values = [0.0, -0.0, 1.5, -2.25, f32::INFINITY, f32::NEG_INFINITY, 6.0e-8, -1.0e-5, 65504.0, 0.1];
        let values: Vec<f32> = values.iter().cycle().take(19).copied().collect();
        for dt in [DType::F16, DType::BF16] {
            let w = HalfMatrix::from_f32(&values, 1, values.len(), dt).unwrap();
            let mut out = vec![f32::NAN; values.len()];
            widen_exact(w.half(), w.row(0), &mut out);
            let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&out), bits(&w.to_f32()), "{dt:?}");
        }
    }
}

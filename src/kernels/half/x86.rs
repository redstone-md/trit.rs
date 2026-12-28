//! Row kernels of the 16-bit matrix and attention paths on x86-64: dot
//! products and weighted sums of rows stored in 16 bits ([`HalfRow`]) or
//! already widened (`&[f32]`), see [`Lanes`].

use std::arch::x86_64::*;

use super::{dot_scalar, widen_into_scalar};
use crate::dtype::{Half, HALF_BYTES};
use crate::kernels::vector;

/// A row whose values the kernels read as vectors of eight `f32`.
pub(crate) trait Lanes: Copy {
    /// Number of values.
    fn len(self) -> usize;

    /// Values `i..i + 8`.
    ///
    /// # Safety
    ///
    /// AVX2 and F16C are available and `i + 8 <= self.len()`.
    unsafe fn load8(self, i: usize) -> __m256;

    /// `Σ x[j] · self[j]` over `j` from `i` to the end of `x`, as [`dot_scalar`]
    /// forms it.
    fn dot_from(self, i: usize, x: &[f32]) -> f32;
}

/// Little-endian 16-bit floats.
#[derive(Clone, Copy)]
pub(crate) struct HalfRow<'a> {
    pub(crate) bytes: &'a [u8],
    pub(crate) half: Half,
}

impl Lanes for HalfRow<'_> {
    #[inline(always)]
    fn len(self) -> usize {
        self.bytes.len() / HALF_BYTES
    }

    #[inline(always)]
    unsafe fn load8(self, i: usize) -> __m256 {
        let h = _mm_loadu_si128(self.bytes.as_ptr().add(HALF_BYTES * i) as *const __m128i);
        match self.half {
            Half::BF16 => _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(h))),
            Half::F16 => _mm256_cvtph_ps(h),
        }
    }

    #[inline(always)]
    fn dot_from(self, i: usize, x: &[f32]) -> f32 {
        dot_scalar(self.half, &x[i..], &self.bytes[i * HALF_BYTES..])
    }
}

impl Lanes for &[f32] {
    #[inline(always)]
    fn len(self) -> usize {
        <[f32]>::len(self)
    }

    #[inline(always)]
    unsafe fn load8(self, i: usize) -> __m256 {
        _mm256_loadu_ps(self.as_ptr().add(i))
    }

    /// Equal to the 16-bit form for the tails of fewer than eight values the
    /// kernels leave (one chunk of [`dot_scalar`]).
    #[inline(always)]
    fn dot_from(self, i: usize, x: &[f32]) -> f32 {
        debug_assert!(x.len() - i < 8);
        vector::dot(&x[i..], &self[i..])
    }
}

/// [`dot_scalar`] of empty operands: an empty float sum is `-0.0`.
pub(super) const EMPTY_SUM: f32 = -0.0;

/// `Σ x[i] · w[i]` for each of `M` vectors `x` of one length against the
/// row `w`, widening each element of `w` once for all of them. Every sum is
/// formed exactly as a lone [`dot`](super::dot) forms it: four accumulators over
/// 32-element steps, then 8-element steps into the first, one reduction tree
/// and the portable tail, so it does not depend on `M`, on the other vectors
/// or on how `w` is stored.
///
/// # Safety
///
/// AVX2, FMA and F16C are available; every `x` holds `xs[0].len()` elements
/// and `w` at least as many.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
pub(crate) unsafe fn dots_avx2<const M: usize, W: Lanes>(xs: [&[f32]; M], w: W) -> [f32; M] {
    let n = xs[0].len();
    debug_assert!(xs.iter().all(|x| x.len() == n) && w.len() >= n);
    let mut acc = [[_mm256_setzero_ps(); 4]; M];
    let mut i = 0;
    while i + 32 <= n {
        for k in 0..4 {
            let wk = w.load8(i + 8 * k);
            for (a, x) in acc.iter_mut().zip(xs) {
                a[k] = _mm256_fmadd_ps(_mm256_loadu_ps(x.as_ptr().add(i + 8 * k)), wk, a[k]);
            }
        }
        i += 32;
    }
    finish_dots(acc, xs, w)
}

/// The end of [`dots_avx2`]: `acc` holds the four accumulators of each vector
/// after the 32-element steps.
///
/// # Safety
///
/// As for [`dots_avx2`].
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
pub(super) unsafe fn finish_dots<const M: usize, W: Lanes>(mut acc: [[__m256; 4]; M], xs: [&[f32]; M], w: W) -> [f32; M] {
    let n = xs[0].len();
    let mut i = n / 32 * 32;
    while i + 8 <= n {
        let wi = w.load8(i);
        for (a, x) in acc.iter_mut().zip(xs) {
            a[0] = _mm256_fmadd_ps(_mm256_loadu_ps(x.as_ptr().add(i)), wi, a[0]);
        }
        i += 8;
    }
    let mut sums = [0.0; M];
    for ((sum, a), x) in sums.iter_mut().zip(acc).zip(xs) {
        let v = _mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3]));
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
        // An empty tail sums to -0.0, which leaves every sum unchanged: skip
        // the call (and the spills around it) when there is none.
        let tail = if i < n { w.dot_from(i, x) } else { EMPTY_SUM };
        *sum = _mm_cvtss_f32(s) + tail;
    }
    sums
}

/// `y[i] += a · w[i]` (`ACC`) or `y[i] = a · w[i]`.
///
/// # Safety
///
/// AVX2, FMA and F16C are available; `w` holds at least `y.len()` elements.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn axpy_avx2<const ACC: bool>(a: f32, w: HalfRow<'_>, y: &mut [f32]) {
    let n = y.len();
    let va = _mm256_set1_ps(a);
    let mut i = 0;
    while i + 8 <= n {
        let p = y.as_mut_ptr().add(i);
        let base = if ACC { _mm256_loadu_ps(p) } else { _mm256_setzero_ps() };
        _mm256_storeu_ps(p, _mm256_fmadd_ps(va, w.load8(i), base));
        i += 8;
    }
    widen_into_scalar::<ACC>(w.half, a, &w.bytes[i * HALF_BYTES..], &mut y[i..]);
}

/// `y_h[i] += Σ_r p_h[r] · w_r[col + i]` for `i < 8·S` and the `H` outputs
/// `y_h`, over the rows `w_r` in order. Each step is the fused multiply-add of
/// [`axpy`](super::axpy) (`fma(p, w, y)`), so every output element goes through
/// exactly the operations of one `axpy` per row, but stays in a register across
/// the rows instead of being loaded and stored for each, and each row is
/// widened once for all outputs.
///
/// # Safety
///
/// AVX2, FMA and F16C are available; every row holds `col + 8·S` elements,
/// every `p_h` at least `rows.len()` and every `y_h` at least `8·S`.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
pub(crate) unsafe fn axpy_rows_avx2<const H: usize, const S: usize, W: Lanes>(
    rows: &[W],
    col: usize,
    ps: [&[f32]; H],
    ys: [&mut [f32]; H],
) {
    debug_assert!(rows.iter().all(|w| w.len() >= col + 8 * S));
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
            *x = w.load8(col + 8 * s);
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

/// [`widen_exact`](super::widen_exact) over whole groups of eight; returns the
/// elements widened.
///
/// # Safety
///
/// AVX2, FMA and F16C are available; `w` holds at least `out.len()` elements.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn widen_avx2(w: HalfRow<'_>, out: &mut [f32]) -> usize {
    let n = out.len() / 8 * 8;
    for i in (0..n).step_by(8) {
        _mm256_storeu_ps(out.as_mut_ptr().add(i), w.load8(i));
    }
    n
}

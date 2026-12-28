//! The row kernels of [`super::x86`] over widened rows on AVX-512: two
//! neighbouring vectors of eight lanes share a `zmm` register, and every lane
//! goes through the same operations in the same order, so the results are the
//! same bit for bit.

use std::arch::x86_64::*;

use super::x86::finish_dots;

/// [`dots_avx2`](super::dots_avx2) of a widened row.
///
/// # Safety
///
/// AVX-512F and F16C are available; every `x` holds `xs[0].len()` elements
/// and `w` at least as many.
#[target_feature(enable = "avx512f,f16c")]
#[inline]
pub(crate) unsafe fn dots_avx512<const M: usize>(xs: [&[f32]; M], w: &[f32]) -> [f32; M] {
    let n = xs[0].len();
    debug_assert!(xs.iter().all(|x| x.len() == n) && w.len() >= n);
    let mut acc = [[_mm512_setzero_ps(); 2]; M];
    for i in (0..n / 32 * 32).step_by(32) {
        let wide = [_mm512_loadu_ps(w.as_ptr().add(i)), _mm512_loadu_ps(w.as_ptr().add(i + 16))];
        for (a, x) in acc.iter_mut().zip(xs) {
            a[0] = _mm512_fmadd_ps(_mm512_loadu_ps(x.as_ptr().add(i)), wide[0], a[0]);
            a[1] = _mm512_fmadd_ps(_mm512_loadu_ps(x.as_ptr().add(i + 16)), wide[1], a[1]);
        }
    }
    let mut lanes = [[_mm256_setzero_ps(); 4]; M];
    for (l, [a, b]) in lanes.iter_mut().zip(acc) {
        *l = [_mm512_castps512_ps256(a), upper(a), _mm512_castps512_ps256(b), upper(b)];
    }
    finish_dots(lanes, xs, w)
}

/// The upper eight lanes.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn upper(v: __m512) -> __m256 {
    _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v)))
}

/// [`axpy_rows_avx2`](super::axpy_rows_avx2) of widened rows, `16·S` elements
/// of every output.
///
/// # Safety
///
/// AVX-512F is available; every row holds `col + 16·S` elements, every `p_h`
/// at least `rows.len()` and every `y_h` at least `16·S`.
#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) unsafe fn axpy_rows_avx512<const H: usize, const S: usize>(rows: &[&[f32]], col: usize, ps: [&[f32]; H], ys: [&mut [f32]; H]) {
    debug_assert!(rows.iter().all(|w| w.len() >= col + 16 * S));
    debug_assert!(ps.iter().all(|p| p.len() >= rows.len()) && ys.iter().all(|y| y.len() >= 16 * S));
    let mut acc = [[_mm512_setzero_ps(); S]; H];
    for (a, y) in acc.iter_mut().zip(&ys) {
        for (s, a) in a.iter_mut().enumerate() {
            *a = _mm512_loadu_ps(y.as_ptr().add(16 * s));
        }
    }
    for (r, w) in rows.iter().enumerate() {
        let mut wide = [_mm512_setzero_ps(); S];
        for (s, x) in wide.iter_mut().enumerate() {
            *x = _mm512_loadu_ps(w.as_ptr().add(col + 16 * s));
        }
        for (a, p) in acc.iter_mut().zip(ps) {
            let va = _mm512_set1_ps(*p.get_unchecked(r));
            for (a, &x) in a.iter_mut().zip(&wide) {
                *a = _mm512_fmadd_ps(va, x, *a);
            }
        }
    }
    for (a, y) in acc.iter().zip(ys) {
        for (s, &a) in a.iter().enumerate() {
            _mm512_storeu_ps(y.as_mut_ptr().add(16 * s), a);
        }
    }
}

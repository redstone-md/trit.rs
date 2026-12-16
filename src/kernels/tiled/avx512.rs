//! The blocked loops of [`super::gemm_into`] on AVX-512: two panels side by
//! side make `2 · NR` output columns, one `zmm` register per panel row, and
//! [`MR`] rows of `A` keep `MR × 2` accumulators in registers. Twice the
//! width of the AVX2 kernel per instruction, and per element the very same
//! chain of fused multiply-adds, so both produce identical bits.

use std::arch::x86_64::*;
use std::ops::Range;
use std::sync::OnceLock;

use super::micro::Product;
use super::{Walk, KC, NR};
use crate::kernels::covers;

/// Rows of `A` per micro-kernel call: `MR × 2` accumulators, two panel
/// vectors and a broadcast take 19 of the 32 `zmm` registers.
const MR: usize = 8;

/// A pair of panels, `[panel][kk · NR + c]`.
type Panels = [[f32; KC * NR]; 2];

/// Whether this CPU runs AVX-512 Foundation.
pub(super) fn available() -> bool {
    static AVX512: OnceLock<bool> = OnceLock::new();
    *AVX512.get_or_init(|| is_x86_feature_detected!("avx512f"))
}

/// [`super::micro::gemm_portable`] over pairs of panels.
///
/// # Safety
/// As for [`super::gemm_into`]; the CPU must support AVX-512F ([`available`]).
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn gemm(product: &Product<'_>, cols: Range<usize>, walk: Walk) {
    let k = product.k;
    let mut panels: Panels = [[0.0; KC * NR]; 2];
    let (lda, ldc) = (product.lda, product.out.stride);
    // An empty `k` still takes one (empty) block, as in `gemm_portable`.
    for (p, d) in walk.steps(cols.len().div_ceil(2 * NR), k.div_ceil(KC).max(1)) {
        let (j0, k0) = (cols.start + 2 * NR * p, d * KC);
        let (width, depth, overwrite) = ((2 * NR).min(cols.end - j0), KC.min(k - k0), k0 == 0 && !walk.accumulate);
        for (h, panel) in panels.iter_mut().enumerate() {
            product.pack(panel, j0 + h * NR, width.saturating_sub(h * NR).min(NR), k0, depth);
        }
        let mut i0 = 0;
        while i0 < product.m {
            let rows = MR.min(product.m - i0);
            let a = &product.a[i0 * lda + k0..];
            let c = product.out.ptr.add(i0 * ldc + j0);
            match rows {
                8 => tile::<8>(a, lda, &panels, depth, c, ldc, width, overwrite),
                7 => tile::<7>(a, lda, &panels, depth, c, ldc, width, overwrite),
                6 => tile::<6>(a, lda, &panels, depth, c, ldc, width, overwrite),
                5 => tile::<5>(a, lda, &panels, depth, c, ldc, width, overwrite),
                4 => tile::<4>(a, lda, &panels, depth, c, ldc, width, overwrite),
                3 => tile::<3>(a, lda, &panels, depth, c, ldc, width, overwrite),
                2 => tile::<2>(a, lda, &panels, depth, c, ldc, width, overwrite),
                _ => tile::<1>(a, lda, &panels, depth, c, ldc, width, overwrite),
            }
            i0 += rows;
        }
    }
}

/// `C[R × width] (=|+=) A[R × depth] · [panel₀ panel₁]` for `width ≤ 2 · NR`.
///
/// # Safety
/// `a` holds `R` rows of `depth` values `lda` apart; `c` is valid for `R`
/// rows of `width` values `ldc` apart; the CPU supports AVX-512F.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn tile<const R: usize>(
    a: &[f32],
    lda: usize,
    panels: &Panels,
    depth: usize,
    c: *mut f32,
    ldc: usize,
    width: usize,
    overwrite: bool,
) {
    debug_assert!(covers(a.len(), R, lda, depth));
    let mut acc = [[_mm512_setzero_ps(); 2]; R];
    let (p0, p1) = (panels[0].as_ptr(), panels[1].as_ptr());
    for kk in 0..depth {
        let b = [_mm512_loadu_ps(p0.add(kk * NR)), _mm512_loadu_ps(p1.add(kk * NR))];
        for (r, acc) in acc.iter_mut().enumerate() {
            let x = _mm512_set1_ps(*a.get_unchecked(r * lda + kk));
            acc[0] = _mm512_fmadd_ps(x, b[0], acc[0]);
            acc[1] = _mm512_fmadd_ps(x, b[1], acc[1]);
        }
    }
    // The columns of each half within `width`.
    let lanes = |n: usize| if n >= NR { __mmask16::MAX } else { (1 << n) - 1 };
    let masks = [lanes(width), lanes(width.saturating_sub(NR))];
    for (r, acc) in acc.iter().enumerate() {
        for (h, (&v, &mask)) in acc.iter().zip(&masks).enumerate().filter(|(_, (_, &mask))| mask != 0) {
            let dst = c.add(r * ldc + h * NR);
            let v = if overwrite { v } else { _mm512_add_ps(_mm512_maskz_loadu_ps(mask, dst), v) };
            _mm512_mask_storeu_ps(dst, mask, v);
        }
    }
}

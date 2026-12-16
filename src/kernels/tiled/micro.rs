//! The blocked loops of [`super::gemm_into`] and their register-blocked
//! micro-kernel: portable Rust, compiled a second time with AVX2 + FMA on
//! x86-64, and NEON on AArch64 (AVX-512 has its own, in `avx512.rs`).

use std::ops::Range;

use super::{Out, PanelSource, Walk, KC, MR, NR};
use crate::kernels::covers;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn gemm_avx2(product: &Product<'_>, cols: Range<usize>, walk: Walk) {
    gemm_portable::<true>(product, cols, walk)
}

/// The blocked loops; `FMA` selects fused multiply-adds (fast only where the
/// CPU has them, slow library calls elsewhere).
#[inline(always)]
pub(super) unsafe fn gemm_portable<const FMA: bool>(product: &Product<'_>, cols: Range<usize>, walk: Walk) {
    let k = product.k;
    let mut panel = [0.0f32; KC * NR];
    // One call site, so that the micro-kernels are inlined (and built for
    // the caller's target features) once.
    // An empty `k` still takes one (empty) block: its overwriting pass
    // writes the zeros of the empty sums.
    for (p, d) in walk.steps(cols.len().div_ceil(NR), k.div_ceil(KC).max(1)) {
        let (j0, k0) = (cols.start + p * NR, d * KC);
        product.panel::<FMA>(&mut panel, j0, NR.min(cols.end - j0), k0, KC.min(k - k0), k0 == 0 && !walk.accumulate);
    }
}

/// The operands of one [`super::gemm_into`] call.
pub(super) struct Product<'a> {
    pub a: &'a [f32],
    pub lda: usize,
    pub m: usize,
    /// The depth of `b`, as checked by the caller (a [`PanelSource`] is safe
    /// code, so it is not asked again).
    pub k: usize,
    pub b: &'a dyn PanelSource,
    pub out: &'a Out,
}

impl Product<'_> {
    /// Pack the panel of `B` at `(j0, k0)`: `width ≤ NR` columns, zeros
    /// past them (all zeros for a panel past the last column).
    #[inline(always)]
    pub(super) fn pack(&self, panel: &mut [f32; KC * NR], j0: usize, width: usize, k0: usize, depth: usize) {
        if width < NR {
            panel.fill(0.0);
        }
        if width > 0 && depth > 0 {
            self.b.pack(j0, width, k0, depth, panel);
        }
    }

    /// Pack the panel of `B` at `(j0, k0)` and multiply every row of `A` with
    /// it: `C[0..m][j0 .. j0 + width] (=|+=) A[0..m][k0 .. k0 + depth] · panel`.
    ///
    /// # Safety
    /// As for [`super::gemm_into`], for the columns `j0 .. j0 + width`.
    #[inline(always)]
    unsafe fn panel<const FMA: bool>(&self, panel: &mut [f32; KC * NR], j0: usize, width: usize, k0: usize, depth: usize, overwrite: bool) {
        self.pack(panel, j0, width, k0, depth);
        let (lda, ldc) = (self.lda, self.out.stride);
        let mut i0 = 0;
        while i0 < self.m {
            let rows = MR.min(self.m - i0);
            let a = &self.a[i0 * lda + k0..];
            let c = self.out.ptr.add(i0 * ldc + j0);
            match rows {
                6 => tile::<6, FMA>(a, lda, panel, depth, c, ldc, width, overwrite),
                5 => tile::<5, FMA>(a, lda, panel, depth, c, ldc, width, overwrite),
                4 => tile::<4, FMA>(a, lda, panel, depth, c, ldc, width, overwrite),
                3 => tile::<3, FMA>(a, lda, panel, depth, c, ldc, width, overwrite),
                2 => tile::<2, FMA>(a, lda, panel, depth, c, ldc, width, overwrite),
                _ => tile::<1, FMA>(a, lda, panel, depth, c, ldc, width, overwrite),
            }
            i0 += rows;
        }
    }
}

/// `C[R × width] (=|+=) A[R × depth] · panel`: the register-blocked micro-kernel.
///
/// # Safety
/// `a` holds `R` rows of `depth` values `lda` apart; `c` is valid for `R`
/// rows of `width` values `ldc` apart.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn tile<const R: usize, const FMA: bool>(
    a: &[f32],
    lda: usize,
    panel: &[f32; KC * NR],
    depth: usize,
    c: *mut f32,
    ldc: usize,
    width: usize,
    overwrite: bool,
) {
    debug_assert!(covers(a.len(), R, lda, depth));
    let acc = accumulate::<R, FMA>(a, lda, panel, depth);
    for (r, acc) in acc.iter().enumerate() {
        let row = std::slice::from_raw_parts_mut(c.add(r * ldc), width);
        if overwrite {
            row.copy_from_slice(&acc[..width]);
        } else {
            row.iter_mut().zip(acc).for_each(|(c, a)| *c += a);
        }
    }
}

/// `A[R × depth] · panel` in registers (portable: auto-vectorised).
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
unsafe fn accumulate<const R: usize, const FMA: bool>(a: &[f32], lda: usize, panel: &[f32; KC * NR], depth: usize) -> [[f32; NR]; R] {
    let mut acc = [[0.0f32; NR]; R];
    for kk in 0..depth {
        let b = &*(panel.as_ptr().add(kk * NR) as *const [f32; NR]);
        for (r, acc) in acc.iter_mut().enumerate() {
            let x = *a.get_unchecked(r * lda + kk);
            for j in 0..NR {
                acc[j] = if FMA { x.mul_add(b[j], acc[j]) } else { x * b[j] + acc[j] };
            }
        }
    }
    acc
}

/// `A[R × depth] · panel` in NEON registers (`R × 4` vectors; LLVM keeps the
/// portable loop scalar on AArch64).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn accumulate<const R: usize, const FMA: bool>(a: &[f32], lda: usize, panel: &[f32; KC * NR], depth: usize) -> [[f32; NR]; R] {
    use std::arch::aarch64::*;
    const V: usize = NR / 4;
    let mut acc = [[vdupq_n_f32(0.0); V]; R];
    for kk in 0..depth {
        let p = panel.as_ptr().add(kk * NR);
        let b: [float32x4_t; V] = std::array::from_fn(|j| vld1q_f32(p.add(4 * j)));
        for (r, acc) in acc.iter_mut().enumerate() {
            let x = vdupq_n_f32(*a.get_unchecked(r * lda + kk));
            for j in 0..V {
                acc[j] = vfmaq_f32(acc[j], b[j], x);
            }
        }
    }
    let mut out = [[0.0f32; NR]; R];
    for (o, acc) in out.iter_mut().zip(&acc) {
        for (j, v) in acc.iter().enumerate() {
            vst1q_f32(o.as_mut_ptr().add(4 * j), *v);
        }
    }
    out
}

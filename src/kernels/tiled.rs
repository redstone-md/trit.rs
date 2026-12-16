//! Cache-blocked `C = A · Bᵀ` for many rows of `A` at once (vision encoders,
//! attention over a whole image). The token-at-a-time kernels of
//! [`super::half`] and [`super::q8`] stream every activation row past each
//! weight row, which is ideal for decoding one token but leaves a batch of a
//! thousand patches bound by cache traffic.
//!
//! Here `B` is consumed in panels of [`NR`] rows and [`KC`] columns, widened
//! to `f32` once into a small `k`-major buffer that stays in L1, and every
//! [`MR`] rows of `A` are multiplied against it in a register-blocked
//! micro-kernel (`MR × NR` accumulators, as in BLIS). The kernel is written
//! once in portable Rust; on x86-64 it is compiled a second time with AVX2 +
//! FMA enabled and chosen at run time, on AArch64 it vectorises to NEON.

use std::ops::Range;

use super::{covers, half, pool};
use crate::dtype::{Half, HALF_BYTES};
use crate::quant::{HalfMatrix, Q8Matrix, Q8_BLOCK};

/// Rows of `A` per micro-kernel call.
pub const MR: usize = 6;
/// Rows of `B` (output columns) per panel.
pub const NR: usize = 16;
/// Depth of a panel: `KC × NR` widened values (16 KiB) stay in L1.
pub const KC: usize = 256;
/// Panels per parallel task.
const PANELS_PER_TASK: usize = 2;

/// Right operand `B` (`n × k`) of `C = A · Bᵀ`, widened to `f32` panel by panel.
pub trait PanelSource: Sync {
    /// `n`: rows of `B`, columns of `C`.
    fn rows(&self) -> usize;
    /// `k`: the shared dimension.
    fn depth(&self) -> usize;
    /// `panel[kk · NR + c] = B[j0 + c][k0 + kk]` for `c < width`, `kk < depth`.
    fn pack(&self, j0: usize, width: usize, k0: usize, depth: usize, panel: &mut [f32]);
}

/// Pack a panel from row segments: `segment(j, k0, out)` widens `B[j][k0 .. k0 + out.len()]`.
fn pack_rows(j0: usize, width: usize, k0: usize, depth: usize, panel: &mut [f32], segment: impl Fn(usize, usize, &mut [f32])) {
    let mut row = [0.0f32; KC];
    for c in 0..width {
        segment(j0 + c, k0, &mut row[..depth]);
        for (kk, &v) in row[..depth].iter().enumerate() {
            panel[kk * NR + c] = v;
        }
    }
}

/// Row-major `f32` rows: `B[j][k] = data[offset + j · stride + k]`.
pub struct Rows<'a> {
    pub data: &'a [f32],
    pub rows: usize,
    pub depth: usize,
    pub stride: usize,
    pub offset: usize,
}

impl<'a> Rows<'a> {
    /// A contiguous `rows × depth` matrix.
    pub fn new(data: &'a [f32], rows: usize, depth: usize) -> Self {
        assert_eq!(rows.checked_mul(depth), Some(data.len()), "matrix buffer has wrong size");
        Self { data, rows, depth, stride: depth, offset: 0 }
    }
}

impl PanelSource for Rows<'_> {
    fn rows(&self) -> usize {
        self.rows
    }

    fn depth(&self) -> usize {
        self.depth
    }

    fn pack(&self, j0: usize, width: usize, k0: usize, depth: usize, panel: &mut [f32]) {
        pack_rows(j0, width, k0, depth, panel, |j, k0, out| {
            let at = self.offset + j * self.stride + k0;
            out.copy_from_slice(&self.data[at..at + out.len()]);
        })
    }
}

/// The transpose of row-major `f32` data: `B[j][k] = data[offset + k · stride + j]`
/// (e.g. the values of attention, `O = P · V`).
pub struct Columns<'a> {
    pub data: &'a [f32],
    pub rows: usize,
    pub depth: usize,
    pub stride: usize,
    pub offset: usize,
}

impl PanelSource for Columns<'_> {
    fn rows(&self) -> usize {
        self.rows
    }

    fn depth(&self) -> usize {
        self.depth
    }

    fn pack(&self, j0: usize, width: usize, k0: usize, depth: usize, panel: &mut [f32]) {
        for kk in 0..depth {
            let at = self.offset + (k0 + kk) * self.stride + j0;
            panel[kk * NR..kk * NR + width].copy_from_slice(&self.data[at..at + width]);
        }
    }
}

impl PanelSource for HalfMatrix {
    fn rows(&self) -> usize {
        HalfMatrix::rows(self)
    }

    fn depth(&self) -> usize {
        self.cols()
    }

    fn pack(&self, j0: usize, width: usize, k0: usize, depth: usize, panel: &mut [f32]) {
        let h = self.half();
        pack_rows(j0, width, k0, depth, panel, |j, k0, out| {
            out.fill(0.0);
            // A SIMD widening (`out += 1 · w`).
            half::axpy(h, 1.0, &self.row(j)[k0 * HALF_BYTES..], out);
        })
    }
}

impl PanelSource for Q8Matrix {
    fn rows(&self) -> usize {
        Q8Matrix::rows(self)
    }

    fn depth(&self) -> usize {
        self.cols()
    }

    fn pack(&self, j0: usize, width: usize, k0: usize, depth: usize, panel: &mut [f32]) {
        pack_rows(j0, width, k0, depth, panel, |j, k0, out| {
            let (codes, scales) = (self.row(j), self.row_scales(j));
            for (i, o) in out.iter_mut().enumerate() {
                let k = k0 + i;
                *o = codes[k] as f32 * Half::F16.get(scales, k / Q8_BLOCK);
            }
        })
    }
}

/// Destination of [`gemm`]: `C[i][j]` at `data[i · stride + j]`. Tasks of
/// [`matmul`] write disjoint column ranges of one shared buffer.
struct Out {
    ptr: *mut f32,
    stride: usize,
}

// SAFETY: every task writes only the columns of its own panels (see `matmul`).
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

/// `C[0..m][cols] = A · Bᵀ` for the output columns `cols` (a range of rows
/// of `B`), single-threaded. `A` is `m × k` with rows `lda ≥ k` apart; `C`
/// rows are `ldc ≥ cols.end` apart and only the columns in `cols` are written.
pub fn gemm(a: &[f32], lda: usize, m: usize, b: &dyn PanelSource, cols: Range<usize>, c: &mut [f32], ldc: usize) {
    let k = b.depth();
    assert!(cols.end <= b.rows(), "output columns {cols:?} beyond the {} rows of B", b.rows());
    assert!(m < 2 || (lda >= k && ldc >= cols.end), "rows of A or C overlap");
    assert!(covers(a.len(), m, lda, k) && covers(c.len(), m, ldc, cols.end), "A or C holds fewer than {m} rows");
    // SAFETY: `a` covers every row read and `c` every element written (checked
    // above without overflow); `c` is borrowed exclusively.
    unsafe { gemm_into(a, lda, m, k, b, cols, &Out { ptr: c.as_mut_ptr(), stride: ldc }) }
}

/// `C = A · Bᵀ` with `A` contiguous `m × k` and `C` contiguous `m × n`, in
/// parallel over panels of output columns on the [`pool`].
pub fn matmul(a: &[f32], m: usize, b: &dyn PanelSource, c: &mut [f32]) {
    let (n, k) = (b.rows(), b.depth());
    assert_eq!(m.checked_mul(k), Some(a.len()), "left operand has wrong size");
    assert_eq!(m.checked_mul(n), Some(c.len()), "output buffer has wrong size");
    let span = PANELS_PER_TASK * NR;
    let out = Out { ptr: c.as_mut_ptr(), stride: n };
    pool::run(n.div_ceil(span), |t| {
        let cols = t * span..((t + 1) * span).min(n);
        // SAFETY: `a` holds `m × k` values (checked above); task `t` writes
        // only columns `cols` of rows `0..m`, disjoint from every other task;
        // `c` holds `m × n` elements and outlives `run`.
        unsafe { gemm_into(a, k, m, k, b, cols, &out) }
    });
}

/// `k` is the depth of `b` as checked by the caller (a [`PanelSource`] is
/// safe code, so it is not asked again).
///
/// # Safety
/// `a` must hold `m` rows of `k` values `lda` apart (they are read
/// unchecked); `out` must be valid for writes of `C[i][j]` for `i < m`,
/// `j ∈ cols`, with no other thread touching those elements during the call.
unsafe fn gemm_into(a: &[f32], lda: usize, m: usize, k: usize, b: &dyn PanelSource, cols: Range<usize>, out: &Out) {
    #[cfg(target_arch = "x86_64")]
    if half::has_simd() {
        return gemm_avx2(a, lda, m, k, b, cols, out);
    }
    gemm_portable::<{ cfg!(target_arch = "aarch64") }>(a, lda, m, k, b, cols, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_avx2(a: &[f32], lda: usize, m: usize, k: usize, b: &dyn PanelSource, cols: Range<usize>, out: &Out) {
    gemm_portable::<true>(a, lda, m, k, b, cols, out)
}

/// The blocked loops; `FMA` selects fused multiply-adds (fast only where the
/// CPU has them, slow library calls elsewhere).
#[inline(always)]
unsafe fn gemm_portable<const FMA: bool>(a: &[f32], lda: usize, m: usize, k: usize, b: &dyn PanelSource, cols: Range<usize>, out: &Out) {
    let mut panel = [0.0f32; KC * NR];
    for j0 in cols.clone().step_by(NR) {
        let width = NR.min(cols.end - j0);
        // An empty `k` still takes one (empty) block: its overwriting pass
        // writes the zeros of the empty sums.
        for k0 in (0..k.max(1)).step_by(KC) {
            let depth = KC.min(k - k0);
            if width < NR {
                panel.fill(0.0);
            }
            if depth > 0 {
                b.pack(j0, width, k0, depth, &mut panel);
            }
            let first = k0 == 0;
            let mut i0 = 0;
            while i0 < m {
                let rows = MR.min(m - i0);
                let a = &a[i0 * lda + k0..];
                let c = out.ptr.add(i0 * out.stride + j0);
                match rows {
                    6 => tile::<6, FMA>(a, lda, &panel, depth, c, out.stride, width, first),
                    5 => tile::<5, FMA>(a, lda, &panel, depth, c, out.stride, width, first),
                    4 => tile::<4, FMA>(a, lda, &panel, depth, c, out.stride, width, first),
                    3 => tile::<3, FMA>(a, lda, &panel, depth, c, out.stride, width, first),
                    2 => tile::<2, FMA>(a, lda, &panel, depth, c, out.stride, width, first),
                    _ => tile::<1, FMA>(a, lda, &panel, depth, c, out.stride, width, first),
                }
                i0 += rows;
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DType;
    use crate::kernels::gemm::transpose;
    use crate::testing::{assert_close, naive_matmul, panic_message, randn_vec};

    #[test]
    fn panels_of_every_source_match_naive() {
        for &(m, k, n) in &[(1, 3, 1), (7, 300, 37), (13, 600, 16), (6, 256, 33)] {
            let a = randn_vec(m * k, 1);
            let w = randn_vec(n * k, 2);
            let want = naive_matmul(&a, &transpose(&w, n, k), m, k, n);
            let mut c = vec![f32::NAN; m * n];
            matmul(&a, m, &Rows::new(&w, n, k), &mut c);
            assert_close(&c, &want, 1e-4);

            // The same product with `B` given column-major (`Bᵀ` stored row-major).
            let wt = transpose(&w, n, k);
            matmul(&a, m, &Columns { data: &wt, rows: n, depth: k, stride: n, offset: 0 }, &mut c);
            assert_close(&c, &want, 1e-4);

            let h = HalfMatrix::from_f32(&w, n, k, DType::BF16).unwrap();
            let want = naive_matmul(&a, &transpose(&h.to_f32(), n, k), m, k, n);
            matmul(&a, m, &h, &mut c);
            assert_close(&c, &want, 1e-4);

            let q = Q8Matrix::quantize(&w, n, k).unwrap();
            let want = naive_matmul(&a, &transpose(&q.to_f32(), n, k), m, k, n);
            matmul(&a, m, &q, &mut c);
            assert_close(&c, &want, 1e-4);
        }
    }

    #[test]
    fn strided_operands_and_column_ranges() {
        let (m, k, n, lda, ldc) = (9, 40, 20, 50, 30);
        let a = randn_vec(m * lda, 3);
        let w = randn_vec(n * k, 4);
        let mut c = vec![7.0; m * ldc];
        gemm(&a, lda, m, &Rows::new(&w, n, k), 3..19, &mut c, ldc);
        for i in 0..m {
            for j in 0..ldc {
                let want = if (3..19).contains(&j) { (0..k).map(|p| a[i * lda + p] * w[j * k + p]).sum() } else { 7.0 };
                assert!((c[i * ldc + j] - want).abs() < 1e-4 * (1.0 + want.abs()), "({i}, {j})");
            }
        }
    }

    #[test]
    fn an_empty_shared_dimension_gives_zeros() {
        let (m, n) = (3, 37);
        let mut c = vec![f32::NAN; m * n];
        matmul(&[], m, &Rows::new(&[], n, 0), &mut c);
        assert!(c.iter().all(|&v| v == 0.0), "A[3×0] · B[37×0]ᵀ: {c:?}");
        // `gemm` zeroes only its columns.
        let mut c = vec![7.0; m * n];
        gemm(&[], 0, m, &Rows::new(&[], n, 0), 2..20, &mut c, n);
        for (i, &v) in c.iter().enumerate() {
            assert_eq!(v, if (2..20).contains(&(i % n)) { 0.0 } else { 7.0 }, "C[{}][{}]", i / n, i % n);
        }
    }

    #[test]
    fn operand_bounds_that_overflow_are_rejected() {
        // Strides whose `(m - 1) · ld + len` wraps to a small number: the old
        // checks passed and the kernel read before `a` / wrote before `c`.
        let backing = [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
        let w = [1.0f32; 4];
        let mut c = [0.0f32; 2];
        let read = panic_message(|| gemm(&backing[4..], usize::MAX - 3, 2, &Rows::new(&w, 1, 4), 0..1, &mut c, 1));
        assert!(read.is_some_and(|m| m.contains("fewer than 2 rows")), "lda wrap accepted: C = {c:?}");
        let mut out = [0.0f32; 4];
        let (head, c) = out.split_at_mut(2);
        let write = panic_message(|| gemm(&backing[4..], 4, 2, &Rows::new(&w, 1, 4), 0..1, &mut c[..1], usize::MAX));
        assert!(write.is_some_and(|m| m.contains("fewer than 2 rows")), "ldc wrap accepted: {head:?}");

        // `m · k` and `m · n` wrap to 0 = the lengths of the empty `A` and `C`.
        let huge = 1 << (usize::BITS / 2);
        let b = Columns { data: &w, rows: huge, depth: huge, stride: 0, offset: 0 };
        let sized = panic_message(|| matmul(&[], huge, &b, &mut []));
        assert!(sized.is_some_and(|m| m.contains("left operand has wrong size")));
        let rows = panic_message(|| Rows::new(&[], huge, huge));
        assert!(rows.is_some_and(|m| m.contains("matrix buffer has wrong size")));
    }
}

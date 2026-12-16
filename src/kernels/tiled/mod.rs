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
//!
//! Deep products (thousands of columns of `A`, as when a gradient flows back
//! through a weight matrix) use [`matmul_add`], which walks the depth in its
//! outer loop so that every panel of a task reuses one cached block of `A`.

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
/// Rows of `A` per task of [`matmul_add`], at most: one depth step of them
/// (`DEEP_ROWS × KC` values, 120 KiB) stays in L2 for every panel of the task.
const DEEP_ROWS: usize = 20 * MR;
/// Columns of `C` per task of [`matmul_add`], at most.
const DEEP_COLS: usize = 32 * NR;
/// Tasks per thread [`matmul_add`] aims for, so that a descheduled thread
/// leaves its share to the others.
const DEEP_TASKS_PER_THREAD: usize = 4;

/// Micro-kernel of a product.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    /// Portable Rust built for the baseline target (SSE2 on x86-64, NEON on AArch64).
    Portable,
    /// The fastest one this CPU runs (AVX2 + FMA where available).
    Best,
}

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
/// [`matmul`] and [`matmul_add`] write disjoint blocks of one shared buffer.
struct Out {
    ptr: *mut f32,
    stride: usize,
}

// SAFETY: every task writes only the elements of its own block (see `matmul`).
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

impl Out {
    /// The same destination from row `i` on.
    ///
    /// # Safety
    /// Row `i` must lie within the buffer.
    unsafe fn at_row(&self, i: usize) -> Self {
        Self { ptr: self.ptr.add(i * self.stride), stride: self.stride }
    }
}

/// How [`gemm_into`] walks its block of `C`.
#[derive(Clone, Copy)]
struct Walk {
    /// Only x86-64 has a second kernel (elsewhere the portable one is the best).
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    kernel: Kernel,
    /// Step through the depth in the outer loop, every panel of a step reusing
    /// the same columns of `A` from cache, instead of finishing one panel of
    /// outputs at a time.
    depth_first: bool,
    /// Add the product to `C` instead of overwriting it.
    accumulate: bool,
}

impl Walk {
    /// Panel by panel, overwriting `C` ([`gemm`], [`matmul`]).
    const PANELS: Self = Self { kernel: Kernel::Best, depth_first: false, accumulate: false };
}

/// `C[0..m][cols] = A · Bᵀ` for the output columns `cols` (a range of rows
/// of `B`), single-threaded. `A` is `m × k` with rows `lda ≥ k` apart; `C`
/// rows are `ldc ≥ cols.end` apart and only the columns in `cols` are written.
pub fn gemm(a: &[f32], lda: usize, m: usize, b: &dyn PanelSource, cols: Range<usize>, c: &mut [f32], ldc: usize) {
    let k = b.depth();
    assert!(cols.end <= b.rows(), "output columns {cols:?} beyond the {} rows of B", b.rows());
    assert!(m < 2 || (lda >= k && ldc >= cols.end), "rows of A or C overlap");
    assert!(covers(a.len(), m, lda, k) && covers(c.len(), m, ldc, cols.end), "A or C holds fewer than {m} rows");
    let out = Out { ptr: c.as_mut_ptr(), stride: ldc };
    // SAFETY: `a` covers every row read and `c` every element written (checked
    // above without overflow); `c` is borrowed exclusively.
    unsafe { gemm_into(&Product { a, lda, m, k, b, out: &out }, cols, Walk::PANELS) }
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
        unsafe { gemm_into(&Product { a, lda: k, m, k, b, out: &out }, cols, Walk::PANELS) }
    });
}

/// `C += A · Bᵀ` with `A` contiguous `m × k` and `C` contiguous `m × n`, for
/// deep products (`k` in the thousands: a gradient flowing back through a
/// weight matrix). Parallel tasks on the [`pool`] own blocks of rows and
/// columns of `C` and walk the depth in their outer loop, so each depth step
/// of their rows of `A` is fetched once for all of their panels.
///
/// Per element the sum runs over the same blocks in the same order as in
/// [`matmul`], so with `C = 0` and [`Kernel::Best`] the two agree bit for bit.
pub fn matmul_add(a: &[f32], m: usize, b: &dyn PanelSource, c: &mut [f32], kernel: Kernel) {
    let (n, k) = (b.rows(), b.depth());
    assert_eq!(m.checked_mul(k), Some(a.len()), "left operand has wrong size");
    assert_eq!(m.checked_mul(n), Some(c.len()), "output buffer has wrong size");
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let panels = n.div_ceil(NR);
    let col_tasks = (DEEP_TASKS_PER_THREAD * rayon::current_num_threads()).max(n.div_ceil(DEEP_COLS)).min(panels);
    let span = panels.div_ceil(col_tasks) * NR;
    let rows = m.div_ceil(m.div_ceil(DEEP_ROWS)).next_multiple_of(MR);
    let (col_tasks, row_tasks) = (n.div_ceil(span), m.div_ceil(rows));
    let walk = Walk { kernel, depth_first: true, accumulate: true };
    let out = Out { ptr: c.as_mut_ptr(), stride: n };
    pool::run(col_tasks * row_tasks, |t| {
        let (i0, j0) = (t / col_tasks * rows, t % col_tasks * span);
        let (m, cols) = (rows.min(m - i0), j0..(j0 + span).min(n));
        // SAFETY: `a` holds `m × k` values (checked above); task `t` writes
        // only rows `i0..i0 + m` of columns `cols`,
        // disjoint from every other task; `c` holds `m × n` elements and outlives `run`.
        unsafe { gemm_into(&Product { a: &a[i0 * k..], lda: k, m, k, b, out: &out.at_row(i0) }, cols, walk) }
    });
}

/// # Safety
/// `product.a` must hold `m` rows of `k` values `lda` apart (they are read
/// unchecked); `product.out` must be valid for writes of `C[i][j]` for
/// `i < m`, `j ∈ cols`, with no other thread touching those elements during
/// the call.
unsafe fn gemm_into(product: &Product<'_>, cols: Range<usize>, walk: Walk) {
    #[cfg(target_arch = "x86_64")]
    if walk.kernel == Kernel::Best && half::has_simd() {
        return gemm_avx2(product, cols, walk);
    }
    gemm_portable::<{ cfg!(target_arch = "aarch64") }>(product, cols, walk)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_avx2(product: &Product<'_>, cols: Range<usize>, walk: Walk) {
    gemm_portable::<true>(product, cols, walk)
}

/// The blocked loops; `FMA` selects fused multiply-adds (fast only where the
/// CPU has them, slow library calls elsewhere).
#[inline(always)]
unsafe fn gemm_portable<const FMA: bool>(product: &Product<'_>, cols: Range<usize>, walk: Walk) {
    let k = product.k;
    let mut panel = [0.0f32; KC * NR];
    // One call site, so that the micro-kernels are inlined (and built for
    // the caller's target features) once.
    // An empty `k` still takes one (empty) block: its overwriting pass
    // writes the zeros of the empty sums.
    let (panels, depths) = (cols.len().div_ceil(NR), k.div_ceil(KC).max(1));
    for step in 0..panels * depths {
        let (p, d) = if walk.depth_first { (step % panels, step / panels) } else { (step / depths, step % depths) };
        let (j0, k0) = (cols.start + p * NR, d * KC);
        product.panel::<FMA>(&mut panel, j0, NR.min(cols.end - j0), k0, KC.min(k - k0), k0 == 0 && !walk.accumulate);
    }
}

/// The operands of one [`gemm_into`] call.
struct Product<'a> {
    a: &'a [f32],
    lda: usize,
    m: usize,
    /// The depth of `b`, as checked by the caller (a [`PanelSource`] is safe
    /// code, so it is not asked again).
    k: usize,
    b: &'a dyn PanelSource,
    out: &'a Out,
}

impl Product<'_> {
    /// Pack the panel of `B` at `(j0, k0)` and multiply every row of `A` with
    /// it: `C[0..m][j0 .. j0 + width] (=|+=) A[0..m][k0 .. k0 + depth] · panel`.
    ///
    /// # Safety
    /// As for [`gemm_into`], for the columns `j0 .. j0 + width`.
    #[inline(always)]
    unsafe fn panel<const FMA: bool>(&self, panel: &mut [f32; KC * NR], j0: usize, width: usize, k0: usize, depth: usize, overwrite: bool) {
        if width < NR {
            panel.fill(0.0);
        }
        if depth > 0 {
            self.b.pack(j0, width, k0, depth, panel);
        }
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

#[cfg(test)]
mod tests;

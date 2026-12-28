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
//! FMA enabled, on AArch64 it vectorises to NEON. CPUs with AVX-512 run a
//! kernel twice as wide over two panels at once. The best one available is
//! chosen at run time; every kernel with fused multiply-adds (all but the
//! portable one on x86-64) gives the same bits.
//!
//! Deep products (thousands of columns of `A`, as when a gradient flows back
//! through a weight matrix) use [`matmul_add`], which walks the depth in its
//! outer loop so that every panel of a task reuses one cached block of `A`.

#[cfg(target_arch = "x86_64")]
mod avx512;
mod micro;
mod sources;
#[cfg(test)]
mod tests;

use std::ops::Range;

#[cfg(target_arch = "x86_64")]
use super::half;
use super::{covers, pool};
use micro::{gemm_portable, Product};
pub use sources::{Columns, Rows};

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
    /// AVX2 + FMA where available (the portable kernel otherwise), even on
    /// CPUs with AVX-512: to compare them.
    #[cfg(target_arch = "x86_64")]
    Avx2,
    /// The fastest one this CPU runs: AVX-512, else AVX2 + FMA, else portable.
    Best,
}

impl Kernel {
    /// Every kernel, from the most portable to the best.
    #[cfg(target_arch = "x86_64")]
    pub const ALL: &[Kernel] = &[Kernel::Portable, Kernel::Avx2, Kernel::Best];
    /// Every kernel, from the most portable to the best.
    #[cfg(not(target_arch = "x86_64"))]
    pub const ALL: &[Kernel] = &[Kernel::Portable, Kernel::Best];

    /// The micro-kernel this runs on this CPU.
    fn micro(self) -> Micro {
        #[cfg(target_arch = "x86_64")]
        match self {
            Kernel::Best if avx512::available() => return Micro::Avx512,
            Kernel::Avx2 | Kernel::Best if half::has_simd() => return Micro::Avx2,
            _ => {}
        }
        Micro::Portable
    }
}

/// A micro-kernel built for one instruction set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Micro {
    Portable,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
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

/// Destination of [`gemm`]: `C[i][j]` at `data[i · stride + j]`. Tasks of
/// [`matmul`] and [`matmul_add`] write disjoint blocks of one shared buffer.
struct Out {
    ptr: *mut f32,
    stride: usize,
}

// SAFETY: every task writes only the elements of its own block (see `matmul`).
unsafe impl Send for Out {}
// SAFETY: as for `Send`: a shared `Out` is only written at disjoint elements.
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

    /// `(group, depth step)` for every group of panels (of one width) and
    /// depth step of a product, in the order of this walk.
    #[inline(always)]
    fn steps(self, groups: usize, depths: usize) -> impl Iterator<Item = (usize, usize)> {
        let depth_first = self.depth_first;
        (0..groups * depths).map(move |s| if depth_first { (s % groups, s / groups) } else { (s / depths, s % depths) })
    }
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
    match walk.kernel.micro() {
        Micro::Portable => gemm_portable::<{ cfg!(target_arch = "aarch64") }>(product, cols, walk),
        #[cfg(target_arch = "x86_64")]
        Micro::Avx2 => micro::gemm_avx2(product, cols, walk),
        #[cfg(target_arch = "x86_64")]
        Micro::Avx512 => avx512::gemm(product, cols, walk),
    }
}

//! CPU compute kernels: vector routines, dense GEMM, packed ternary GEMM,
//! 16-bit weight GEMM, softmax and attention.
//!
//! Kernels operate on raw slices and know nothing about autograd; the tensor
//! and `nn` layers wrap them with gradient rules. Inference code paths call
//! them directly to avoid any graph bookkeeping.

pub mod attention;
pub mod buffers;
pub mod codebook;
pub mod gemm;
pub mod half;
pub mod low_rank;
#[cfg(target_arch = "aarch64")]
mod neon;
pub mod par;
pub mod planar2;
pub mod pool;
pub mod q8;
pub mod softmax;
pub mod ternary;
pub mod tiled;
pub mod vector;

/// Whether a buffer of `available` elements holds `rows` rows of `len`
/// elements `stride` apart, i.e. `(rows − 1) · stride + len ≤ available`
/// without overflowing `usize` (in release builds an unchecked product wraps
/// and would pass). Kernels that index strided operands unchecked assert this.
pub(crate) fn covers(available: usize, rows: usize, stride: usize, len: usize) -> bool {
    rows == 0 || (rows - 1).checked_mul(stride).and_then(|n| n.checked_add(len)).is_some_and(|n| n <= available)
}

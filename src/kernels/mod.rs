//! CPU compute kernels: vector routines, dense GEMM, packed ternary GEMM,
//! 16-bit weight GEMM, softmax and attention.
//!
//! Kernels operate on raw slices and know nothing about autograd; the tensor
//! and `nn` layers wrap them with gradient rules. Inference code paths call
//! them directly to avoid any graph bookkeeping.

pub mod attention;
pub mod gemm;
pub mod half;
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

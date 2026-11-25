//! CPU compute kernels: dense GEMM, packed ternary GEMM and attention.
//!
//! Kernels operate on raw slices and know nothing about autograd; the tensor
//! and `nn` layers wrap them with gradient rules. Inference code paths call
//! them directly to avoid any graph bookkeeping.

pub mod attention;
pub mod gemm;
pub mod ternary;

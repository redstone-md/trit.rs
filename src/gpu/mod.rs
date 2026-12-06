//! Portable GPU backend for the packed ternary projections (feature `gpu`).
//!
//! The host memory bandwidth is the wall the CPU kernels already hit: a
//! ternary weight row must be read once per token, so decode speed is
//! proportional to memory bandwidth. Even a modest discrete GPU widens that
//! by an order of magnitude (the research notes in `.knowledge` measure
//! ~32 GB/s host vs 360+ GB/s for an entry RTX card), and the packed
//! `Planar2` weight format needs no change at all: the same bytes are
//! uploaded once and the shader decodes the two-bit codes in registers.
//!
//! Scope of this first version: W2A8 matrix×vector products of one token
//! (`M=1`) with per-128-block scales — the decode-path hot operation.
//! Everything else (attention, norms, routing, embedding) stays on the CPU,
//! as does any machine without a compute-capable adapter: [`Gpu::try_new`]
//! simply returns `None` and the caller uses the CPU kernels. Correctness is
//! validated against the scalar CPU kernel on the software Vulkan adapter
//! (llvmpipe), which needs no GPU hardware.

pub mod dispatch;
mod matmul;

pub use matmul::{Gpu, W2a8Matrix};

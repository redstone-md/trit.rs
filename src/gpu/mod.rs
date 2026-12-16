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
//! Scope: W2A8 matrix products — packed ternary weights with a tensor scale
//! or per-128-block scales, int8 activations with per-token or per-block
//! scales — of one token or a batch. A workgroup decodes each weight block
//! once and reuses it for a tile of tokens, as the CPU tile kernels do.
//! [`dispatch`] sends decode projections here. Everything else (attention,
//! norms, routing, embedding) stays on the CPU, as does any machine without
//! a compute-capable adapter: [`Gpu::try_new`] simply returns `None` and the
//! caller uses the CPU kernels. Correctness is validated against the CPU
//! kernels on the software Vulkan adapter (lavapipe), which needs no GPU
//! hardware.

mod context;
pub mod dispatch;
mod matmul;

pub use context::Gpu;
pub use matmul::W2a8Matrix;

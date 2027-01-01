//! Fused differentiable operations (`torch.nn.functional` analogue).
//!
//! These are implemented as single autograd nodes instead of compositions of
//! primitive ops, which keeps memory use and graph size small for the hot
//! paths of a transformer.

mod attention;
mod dropout;
mod embedding;
mod frozen;
mod loss;
mod norm;
mod quant;
mod rope;
#[cfg(test)]
mod tests;

pub use attention::{scaled_dot_product_attention, windowed_attention, windowed_attention_scaled};
pub use dropout::dropout;
pub use embedding::{embedding, half_embedding, packed_embedding, q8_embedding};
pub use frozen::{codebook_linear, codebook_linear_many, half_linear, packed_linear, packed_linear_many, q8_linear, FrozenWeight};
pub use loss::{binary_cross_entropy, cross_entropy, mse_loss};
pub use norm::rms_norm;
pub use quant::{activation_quant, activation_quant_with, ternary_ste};
pub use rope::{rope, RopeTables};

use crate::kernels::gemm;
use crate::kernels::vector::{add_assign, sum_rows_into};
use crate::tensor::{Backward, Ctx, Shape, Tensor};

fn rows_of(x: &Tensor) -> (usize, usize) {
    let width = x.shape().last();
    (x.numel() / width.max(1), width)
}

// ── linear ────────────────────────────────────────────────────────────────

struct LinearBackward {
    m: usize,
    k: usize,
    n: usize,
}

impl Backward for LinearBackward {
    fn name(&self) -> &'static str {
        "LinearBackward"
    }

    fn backward(&self, ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let (m, k, n) = (self.m, self.k, self.n);
        let x = ctx.input(0).data();
        let w = ctx.input(1).data();
        let dx = ctx.grad_for(0, || {
            let mut dx = vec![0.0; m * k];
            gemm::matmul_nn(grad, &w, &mut dx, m, n, k, false);
            dx
        });
        let dw = ctx.grad_for(1, || {
            let mut dw = vec![0.0; n * k];
            gemm::matmul_tn(grad, &x, &mut dw, n, m, k, false);
            dw
        });
        let mut grads = vec![dx, dw];
        if ctx.num_inputs() > 2 {
            grads.push(ctx.grad_for(2, || {
                let mut db = vec![0.0; n];
                sum_rows_into(grad, n, &mut db);
                db
            }));
        }
        grads
    }
}

/// `y = x · Wᵀ + b` with `x: [..., in]`, `W: [out, in]`, `b: [out]`.
pub fn linear(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Tensor {
    let (m, k) = rows_of(x);
    let (n, k2) = (weight.size(0), weight.size(1));
    assert_eq!(k, k2, "linear: input features {k} vs weight {}", weight.shape());
    let mut y = vec![0.0; m * n];
    gemm::matmul_nt(&x.data(), &weight.data(), &mut y, m, k, n, false);
    let mut inputs = vec![x.clone(), weight.clone()];
    if let Some(b) = bias {
        assert_eq!(b.numel(), n, "linear: bias size");
        let bd = b.data();
        y.chunks_mut(n).for_each(|row| add_assign(row, &bd));
        inputs.push(b.clone());
    }
    let mut dims = x.dims().to_vec();
    *dims.last_mut().expect("linear input must have rank >= 1") = n;
    Tensor::from_op(y, dims, LinearBackward { m, k, n }, inputs)
}

// ── attention heads ──────────────────────────────────────────────────────

/// Reshape helper used by attention layers: `[B, T, H·D] → [B, T, H, D]`.
pub fn split_heads(x: &Tensor, heads: usize) -> Tensor {
    let d = x.dims();
    let (b, t, hd) = (d[0], d[1], d[2]);
    x.reshape(Shape::from([b, t, heads, hd / heads]))
}

/// Inverse of [`split_heads`].
pub fn merge_heads(x: &Tensor) -> Tensor {
    let d = x.dims();
    x.reshape(Shape::from([d[0], d[1], d[2] * d[3]]))
}

//! Linear maps with frozen weights (packed ternary, 16-bit, 8-bit).

use std::sync::Arc;

use super::rows_of;
use crate::kernels::{codebook, half, q8, ternary};
use crate::quant::{ActQuant, CodebookMatrix, HalfMatrix, PackedTernary, Q8Matrix};
use crate::tensor::{Backward, Ctx, Tensor};

/// A frozen `[out, in]` weight matrix with its own input-gradient kernel.
pub trait FrozenWeight: Send + Sync + 'static {
    /// Name of the backward node.
    const BACKWARD: &'static str;
    fn out_features(&self) -> usize;
    fn in_features(&self) -> usize;
    /// `dx += dy · W`.
    fn input_grad(&self, dy: &[f32], tokens: usize, dx: &mut [f32]);
}

/// Implement [`FrozenWeight`] for a matrix type with `rows()`/`cols()` and an
/// input-gradient kernel `kernel(dy, tokens, weight, dx)`.
macro_rules! frozen_weight {
    ($ty:ty, $backward:literal, $kernel:path) => {
        impl FrozenWeight for $ty {
            const BACKWARD: &'static str = $backward;
            fn out_features(&self) -> usize {
                self.rows()
            }
            fn in_features(&self) -> usize {
                self.cols()
            }
            fn input_grad(&self, dy: &[f32], tokens: usize, dx: &mut [f32]) {
                $kernel(dy, tokens, self, dx);
            }
        }
    };
}

frozen_weight!(PackedTernary, "PackedLinearBackward", ternary::matmul_transposed_f32);
frozen_weight!(HalfMatrix, "HalfLinearBackward", half::matmul_transposed);
frozen_weight!(Q8Matrix, "Q8LinearBackward", q8::matmul_transposed);
frozen_weight!(CodebookMatrix, "CodebookLinearBackward", codebook::matmul_transposed);

struct FrozenLinearBackward<W> {
    weight: Arc<W>,
    tokens: usize,
}

impl<W: FrozenWeight> Backward for FrozenLinearBackward<W> {
    fn name(&self) -> &'static str {
        W::BACKWARD
    }

    fn backward(&self, _ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let mut dx = vec![0.0; self.tokens * self.weight.in_features()];
        self.weight.input_grad(grad, self.tokens, &mut dx);
        vec![Some(dx)]
    }
}

/// `x · Wᵀ` for a frozen weight, computed by `forward(x, tokens, y)`;
/// gradients flow to the input only.
fn frozen_linear<W: FrozenWeight>(x: &Tensor, weight: &Arc<W>, forward: impl FnOnce(&[f32], usize, &mut [f32])) -> Tensor {
    let (tokens, k) = rows_of(x);
    let (out, inp) = (weight.out_features(), weight.in_features());
    assert_eq!(k, inp, "frozen linear: input features {k} vs weight {out}x{inp}");
    let mut y = vec![0.0; tokens * out];
    forward(&x.data(), tokens, &mut y);
    frozen_output(x, weight, y)
}

/// Wrap `y = x · Wᵀ` (already computed) as a tensor with the frozen-linear gradient.
fn frozen_output<W: FrozenWeight>(x: &Tensor, weight: &Arc<W>, y: Vec<f32>) -> Tensor {
    let (tokens, _) = rows_of(x);
    let mut dims = x.dims().to_vec();
    *dims.last_mut().expect("rank >= 1") = weight.out_features();
    Tensor::from_op(y, dims, FrozenLinearBackward { weight: weight.clone(), tokens }, vec![x.clone()])
}

/// Linear map with frozen packed ternary weights. With `quantize_activations`
/// the int8 kernel is used (exactly matching [`activation_quant`] in training);
/// the input gradient is straight-through over the activation quantisation.
///
/// [`activation_quant`]: super::activation_quant
pub fn packed_linear(x: &Tensor, weight: &Arc<PackedTernary>, act: impl Into<ActQuant>) -> Tensor {
    match act.into() {
        ActQuant::None => frozen_linear(x, weight, |xd, tokens, y| ternary::matmul_f32(xd, tokens, weight, y)),
        mode => packed_linear_many(x, &[weight], mode).pop().expect("one output per weight"),
    }
}

/// Several int8 [`packed_linear`] maps of the same input: the activations are
/// quantised once and all matrices are evaluated in one kernel pass — on the
/// GPU for the matrices it takes (feature `gpu`, see
/// [`ternary::matmul_i8_routed`]), whatever the number of tokens.
pub fn packed_linear_many(x: &Tensor, weights: &[&Arc<PackedTernary>], act: ActQuant) -> Vec<Tensor> {
    let (_, k) = rows_of(x);
    assert!(weights.iter().all(|w| w.cols() == k), "packed linear: input features {k} do not match every weight");
    assert!(act != ActQuant::None, "fused packed projections quantise their input");
    let q = ternary::QuantizedRows::quantize_with(&x.data(), k, act);
    let pairs: Vec<_> = weights.iter().map(|&w| (&q, w)).collect();
    ternary::matmul_i8_routed(&pairs).into_iter().zip(weights).map(|(y, w)| frozen_output(x, w, y)).collect()
}

/// Linear map with frozen 16-bit weights (`x · Wᵀ`).
pub fn half_linear(x: &Tensor, weight: &Arc<HalfMatrix>) -> Tensor {
    frozen_linear(x, weight, |xd, tokens, y| half::matmul(xd, tokens, weight, y))
}

/// Linear map with frozen 8-bit weights (`x · Wᵀ`).
pub fn q8_linear(x: &Tensor, weight: &Arc<Q8Matrix>) -> Tensor {
    frozen_linear(x, weight, |xd, tokens, y| q8::matmul(xd, tokens, weight, y))
}

/// Linear map with frozen weights in a codebook encoding (`x · Wᵀ`), on int8
/// activations.
pub fn codebook_linear(x: &Tensor, weight: &Arc<CodebookMatrix>) -> Tensor {
    codebook_linear_many(x, &[weight]).pop().expect("one output per weight")
}

/// Several [`codebook_linear`] maps of the same input, quantised once, in one
/// kernel pass.
pub fn codebook_linear_many(x: &Tensor, weights: &[&Arc<CodebookMatrix>]) -> Vec<Tensor> {
    let (_, k) = rows_of(x);
    assert!(weights.iter().all(|w| w.cols() == k), "frozen linear: input features {k} do not match every weight");
    let q = ternary::QuantizedRows::quantize_with(&x.data(), k, codebook::ACTIVATIONS);
    let pairs: Vec<_> = weights.iter().map(|&w| (&q, w)).collect();
    codebook::matmul_grouped(&pairs).into_iter().zip(weights).map(|(y, w)| frozen_output(x, w, y)).collect()
}

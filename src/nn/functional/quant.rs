//! Straight-through quantisation of weights and activations.

use rayon::prelude::*;

use super::rows_of;
use crate::quant::{fake_quantize_absmean, fake_quantize_row_i8, ActQuant};
use crate::tensor::{PassThrough, Tensor};

/// BitNet b1.58 weight quantisation: `RoundClip(W / mean|W|, -1, 1) · mean|W|`
/// in the forward pass, identity gradient in the backward pass.
pub fn ternary_ste(weight: &Tensor) -> Tensor {
    let (q, _) = fake_quantize_absmean(&weight.data());
    Tensor::from_op(q, weight.shape().clone(), PassThrough("TernarySTE"), vec![weight.clone()])
}

/// Per-token absmax int8 activation quantisation with identity gradient.
pub fn activation_quant(x: &Tensor) -> Tensor {
    activation_quant_with(x, ActQuant::Token)
}

/// Straight-through int8 fake-quantisation with the scale groups of `mode`
/// (identity for [`ActQuant::None`]).
pub fn activation_quant_with(x: &Tensor, mode: ActQuant) -> Tensor {
    if mode == ActQuant::None {
        return x.clone();
    }
    let (_, w) = rows_of(x);
    let group = mode.group(w);
    let mut out = vec![0.0; x.numel()];
    out.par_chunks_mut(w)
        .zip(x.data().par_chunks(w))
        .for_each(|(o, row)| o.chunks_mut(group).zip(row.chunks(group)).for_each(|(o, part)| fake_quantize_row_i8(part, o)));
    Tensor::from_op(out, x.shape().clone(), PassThrough("ActivationQuantSTE"), vec![x.clone()])
}

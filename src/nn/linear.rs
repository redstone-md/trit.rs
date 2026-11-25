//! Linear layers: dense, ternary (quantisation-aware) and packed ternary.

use std::sync::Arc;

use super::functional as F;
use super::names::{BIAS, WEIGHT};
use super::{Buffer, Forward, Init, Module, Param, Projection};
use crate::quant::{HalfMatrix, PackedTernary, TernaryLayout};
use crate::tensor::Tensor;
use crate::Result;

/// `y = x Wᵀ + b` with full-precision weights (`torch.nn.Linear`).
pub struct Linear {
    weight: Tensor,
    bias: Option<Tensor>,
}

impl Linear {
    pub fn new(in_features: usize, out_features: usize, bias: bool) -> Self {
        let init = Init::KaimingUniform { fan_in: in_features };
        let weight = init.tensor(&[out_features, in_features]).requires_grad_();
        let bias = bias.then(|| init.tensor(&[out_features]).requires_grad_());
        Self { weight, bias }
    }

    pub fn from_parts(weight: Tensor, bias: Option<Tensor>) -> Self {
        assert_eq!(weight.ndim(), 2, "linear weight must be [out, in]");
        Self { weight, bias }
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }
}

impl Module for Linear {
    fn own_params(&self) -> Vec<Param> {
        let mut p = vec![Param::dense(WEIGHT, &self.weight)];
        if let Some(b) = &self.bias {
            p.push(Param::dense(BIAS, b));
        }
        p
    }
}

impl Forward for Linear {
    fn forward(&self, x: &Tensor) -> Tensor {
        F::linear(x, &self.weight, self.bias.as_ref())
    }
}

impl Projection for Linear {
    fn in_features(&self) -> usize {
        self.weight.size(1)
    }

    fn out_features(&self) -> usize {
        self.weight.size(0)
    }
}

/// BitNet b1.58 linear layer for quantisation-aware training.
///
/// Holds latent `f32` weights; the forward pass uses their absmean ternary
/// quantisation (and optionally int8 activations) with straight-through
/// gradients, so the trained model maps exactly onto [`PackedBitLinear`].
pub struct BitLinear {
    weight: Tensor,
    quantize_activations: bool,
}

impl BitLinear {
    pub fn new(in_features: usize, out_features: usize, quantize_activations: bool) -> Self {
        let weight = Init::KaimingUniform { fan_in: in_features }.tensor(&[out_features, in_features]).requires_grad_();
        Self { weight, quantize_activations }
    }

    pub fn from_weight(weight: Tensor, quantize_activations: bool) -> Self {
        assert_eq!(weight.ndim(), 2, "bit-linear weight must be [out, in]");
        Self { weight, quantize_activations }
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// Pack the current latent weights.
    pub fn pack(&self) -> Result<PackedBitLinear> {
        Ok(PackedBitLinear::new(PackedTernary::from_weight(&self.weight, TernaryLayout::COMPUTE)?, self.quantize_activations))
    }
}

impl Module for BitLinear {
    fn own_params(&self) -> Vec<Param> {
        vec![Param::ternary(WEIGHT, &self.weight)]
    }
}

impl Forward for BitLinear {
    fn forward(&self, x: &Tensor) -> Tensor {
        let x = if self.quantize_activations { F::activation_quant(x) } else { x.clone() };
        F::linear(&x, &F::ternary_ste(&self.weight), None)
    }
}

impl Projection for BitLinear {
    fn in_features(&self) -> usize {
        self.weight.size(1)
    }

    fn out_features(&self) -> usize {
        self.weight.size(0)
    }
}

/// Frozen ternary linear layer backed by packed weights in the compute layout
/// ([`TernaryLayout::COMPUTE`](crate::quant::TernaryLayout), possibly
/// memory-mapped). Used for inference and as the base of LoRA fine-tuning.
pub struct PackedBitLinear {
    weight: Arc<PackedTernary>,
    quantize_activations: bool,
}

impl PackedBitLinear {
    /// Wrap packed weights, converting them to the compute layout if needed
    /// (archival 3-bit files are repacked to 2 bits per weight on load).
    pub fn new(weight: PackedTernary, quantize_activations: bool) -> Self {
        Self { weight: Arc::new(weight.into_layout(TernaryLayout::COMPUTE)), quantize_activations }
    }

    pub fn packed(&self) -> &PackedTernary {
        &self.weight
    }
}

impl Module for PackedBitLinear {
    fn own_buffers(&self) -> Vec<(String, Buffer)> {
        vec![(WEIGHT.into(), Buffer::Packed(self.weight.clone()))]
    }
}

impl Forward for PackedBitLinear {
    fn forward(&self, x: &Tensor) -> Tensor {
        F::packed_linear(x, &self.weight, self.quantize_activations)
    }
}

/// Frozen dense linear layer with 16-bit weights used straight from storage.
pub struct HalfLinear {
    weight: Arc<HalfMatrix>,
}

impl HalfLinear {
    pub fn new(weight: Arc<HalfMatrix>) -> Self {
        Self { weight }
    }
}

impl Module for HalfLinear {
    fn own_buffers(&self) -> Vec<(String, Buffer)> {
        vec![(WEIGHT.into(), Buffer::Half(self.weight.clone()))]
    }
}

impl Forward for HalfLinear {
    fn forward(&self, x: &Tensor) -> Tensor {
        F::half_linear(x, &self.weight)
    }
}

impl Projection for HalfLinear {
    fn in_features(&self) -> usize {
        self.weight.cols()
    }

    fn out_features(&self) -> usize {
        self.weight.rows()
    }
}

impl Projection for PackedBitLinear {
    fn in_features(&self) -> usize {
        self.weight.cols()
    }

    fn out_features(&self) -> usize {
        self.weight.rows()
    }

    fn packed_int8(&self) -> Option<&Arc<PackedTernary>> {
        self.quantize_activations.then_some(&self.weight)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitlinear_and_packed_agree() {
        crate::rng::manual_seed(4);
        let layer = BitLinear::new(12, 6, true);
        let packed = layer.pack().unwrap();
        let x = Tensor::randn([2, 3, 12]);
        let a = layer.forward(&x);
        let b = packed.forward(&x);
        assert_eq!(a.dims(), &[2, 3, 6]);
        assert!(a.allclose(&b, 1e-4, 1e-4));
        assert_eq!(packed.num_parameters(), 72);
        assert!(packed.named_params().is_empty());
    }

    #[test]
    fn linear_param_names() {
        let l = Linear::new(3, 2, true);
        let names = l.parameter_names();
        assert_eq!(names, vec!["weight", "bias"]);
        assert_eq!(l.num_parameters(), 8);
    }
}

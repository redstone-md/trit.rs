//! Linear layers: dense, ternary (quantisation-aware) and packed ternary.

use std::sync::Arc;

use super::functional as F;
use super::names::{BIAS, WEIGHT};
use super::{Buffer, Forward, Init, Module, Param, Projection, Shortlist};
use crate::quant::{ActQuant, CodebookMatrix, HalfMatrix, PackedTernary, Q8Matrix, TernaryLayout};
use crate::tensor::Tensor;
use crate::Result;

/// Outputs to each one kept from which on a [`Shortlist`] pays off.
const SHORTLISTED: usize = 64;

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
    act: ActQuant,
}

impl BitLinear {
    /// `act` is an [`ActQuant`] or a bool (`true` = per-token int8).
    pub fn new(in_features: usize, out_features: usize, act: impl Into<ActQuant>) -> Self {
        let weight = Init::KaimingUniform { fan_in: in_features }.tensor(&[out_features, in_features]).requires_grad_();
        Self { weight, act: act.into() }
    }

    pub fn from_weight(weight: Tensor, act: impl Into<ActQuant>) -> Self {
        assert_eq!(weight.ndim(), 2, "bit-linear weight must be [out, in]");
        Self { weight, act: act.into() }
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// Pack the current latent weights as the forward pass quantises them.
    pub fn pack(&self) -> Result<PackedBitLinear> {
        Ok(PackedBitLinear::new(PackedTernary::from_latent(&self.weight, TernaryLayout::COMPUTE)?, self.act))
    }
}

impl Module for BitLinear {
    fn own_params(&self) -> Vec<Param> {
        vec![Param::ternary(WEIGHT, &self.weight)]
    }
}

impl Forward for BitLinear {
    fn forward(&self, x: &Tensor) -> Tensor {
        let x = F::activation_quant_with(x, self.act);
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
    act: ActQuant,
}

impl PackedBitLinear {
    /// Wrap packed weights, converting them to the compute layout if needed
    /// (archival 3-bit files are repacked to 2 bits per weight on load).
    pub fn new(weight: PackedTernary, act: impl Into<ActQuant>) -> Self {
        Self::from_shared(Arc::new(weight.into_layout(TernaryLayout::COMPUTE)), act)
    }

    /// Wrap shared packed weights (converted to the compute layout if needed).
    pub fn from_shared(weight: Arc<PackedTernary>, act: impl Into<ActQuant>) -> Self {
        let weight = if weight.layout() == TernaryLayout::COMPUTE { weight } else { Arc::new(weight.to_layout(TernaryLayout::COMPUTE)) };
        Self { weight, act: act.into() }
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
        F::packed_linear(x, &self.weight, self.act)
    }
}

/// A frozen dense matrix type that can act as a projection.
pub trait DenseWeight: F::FrozenWeight {
    /// `x · Wᵀ`.
    fn linear(x: &Tensor, weight: &Arc<Self>) -> Tensor;
    fn buffer(weight: &Arc<Self>) -> Buffer;
    /// Row `r` as `f32`.
    fn row_f32(&self, r: usize, out: &mut [f32]);
    /// The matrix of `rows` in the given order.
    fn take_rows(&self, rows: &[u32]) -> Self;
    /// The weights, if they are in a codebook encoding.
    fn codebook(_weight: &Arc<Self>) -> Option<&Arc<CodebookMatrix>> {
        None
    }
}

impl DenseWeight for HalfMatrix {
    fn linear(x: &Tensor, weight: &Arc<Self>) -> Tensor {
        F::half_linear(x, weight)
    }
    fn buffer(weight: &Arc<Self>) -> Buffer {
        Buffer::Half(weight.clone())
    }
    fn row_f32(&self, r: usize, out: &mut [f32]) {
        self.row_f32(r, out)
    }
    fn take_rows(&self, rows: &[u32]) -> Self {
        self.take_rows(rows)
    }
}

impl DenseWeight for Q8Matrix {
    fn linear(x: &Tensor, weight: &Arc<Self>) -> Tensor {
        F::q8_linear(x, weight)
    }
    fn buffer(weight: &Arc<Self>) -> Buffer {
        Buffer::Q8(weight.clone())
    }
    fn row_f32(&self, r: usize, out: &mut [f32]) {
        self.row_f32(r, out)
    }
    fn take_rows(&self, rows: &[u32]) -> Self {
        self.take_rows(rows)
    }
}

impl DenseWeight for CodebookMatrix {
    fn linear(x: &Tensor, weight: &Arc<Self>) -> Tensor {
        F::codebook_linear(x, weight)
    }
    fn buffer(weight: &Arc<Self>) -> Buffer {
        Buffer::Codebook(weight.clone())
    }
    fn row_f32(&self, r: usize, out: &mut [f32]) {
        self.row_f32(r, out)
    }
    fn take_rows(&self, rows: &[u32]) -> Self {
        self.take_rows(rows)
    }
    fn codebook(weight: &Arc<Self>) -> Option<&Arc<CodebookMatrix>> {
        Some(weight)
    }
}

/// Frozen dense linear layer whose weights are used straight from storage.
pub struct FrozenLinear<W> {
    weight: Arc<W>,
}

/// Frozen linear layer with 16-bit weights.
pub type HalfLinear = FrozenLinear<HalfMatrix>;
/// Frozen linear layer with 8-bit weights.
pub type Q8Linear = FrozenLinear<Q8Matrix>;
/// Frozen linear layer with weights in a codebook encoding.
pub type CodebookLinear = FrozenLinear<CodebookMatrix>;

impl<W> FrozenLinear<W> {
    pub fn new(weight: Arc<W>) -> Self {
        Self { weight }
    }

    pub(super) fn weight(&self) -> &Arc<W> {
        &self.weight
    }
}

impl<W: DenseWeight> Module for FrozenLinear<W> {
    fn own_buffers(&self) -> Vec<(String, Buffer)> {
        vec![(WEIGHT.into(), W::buffer(&self.weight))]
    }
}

impl<W: DenseWeight> Forward for FrozenLinear<W> {
    fn forward(&self, x: &Tensor) -> Tensor {
        W::linear(x, &self.weight)
    }
}

impl<W: DenseWeight> Projection for FrozenLinear<W> {
    fn in_features(&self) -> usize {
        self.weight.in_features()
    }

    fn out_features(&self) -> usize {
        self.weight.out_features()
    }

    fn codebook(&self) -> Option<&Arc<CodebookMatrix>> {
        W::codebook(&self.weight)
    }

    fn shortlist(&self, keep: usize) -> Option<Result<Shortlist>> {
        (self.out_features() >= keep * SHORTLISTED).then(|| Shortlist::new(&self.weight, keep))
    }
}

impl Projection for PackedBitLinear {
    fn in_features(&self) -> usize {
        self.weight.cols()
    }

    fn out_features(&self) -> usize {
        self.weight.rows()
    }

    fn packed_int8(&self) -> Option<(&Arc<PackedTernary>, ActQuant)> {
        (self.act != ActQuant::None).then_some((&self.weight, self.act))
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

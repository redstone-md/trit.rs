//! Basic layers and containers.

use std::sync::atomic::{AtomicBool, Ordering};

use super::functional as F;
use super::names::WEIGHT;
use super::Rotation;
use super::{Buffer, Forward, Init, Matrix, Module, Param};
use crate::quant::ActQuant;
use crate::tensor::Tensor;

/// Token embedding table `[vocab, hidden]` (`torch.nn.Embedding`).
pub struct Embedding {
    table: Matrix,
    /// Input quantisation when a packed table is used as the output projection.
    act: ActQuant,
    /// Rows are stored rotated (see [`Rotation`]) and rotated back on lookup.
    rotation: Option<Rotation>,
}

impl Embedding {
    pub fn new(vocab: usize, hidden: usize) -> Self {
        Self::from_weight(Init::Normal { mean: 0.0, std: 1.0 }.tensor(&[vocab, hidden]).requires_grad_())
    }

    pub fn from_weight(weight: Tensor) -> Self {
        assert_eq!(weight.ndim(), 2, "embedding weight must be [vocab, hidden]");
        Self { table: Matrix::Tensor(weight), act: ActQuant::None, rotation: None }
    }

    /// Embedding over a trainable tensor or a frozen 16-bit or packed table.
    pub fn from_matrix(table: Matrix) -> Self {
        match table {
            Matrix::Tensor(t) => Self::from_weight(t),
            frozen => Self { table: frozen, act: ActQuant::None, rotation: None },
        }
    }

    /// The table's rows are stored rotated by `rotation`.
    pub fn with_rotation(mut self, rotation: Option<Rotation>) -> Self {
        self.rotation = rotation;
        self
    }

    /// Quantise the inputs of the tied output projection like `act` (packed tables only).
    pub fn with_act_quant(mut self, act: ActQuant) -> Self {
        self.act = act;
        self
    }

    /// The trainable weight (`None` for a frozen table).
    pub fn weight(&self) -> Option<&Tensor> {
        match &self.table {
            Matrix::Tensor(t) => Some(t),
            Matrix::Half(_) | Matrix::Q8(_) | Matrix::Packed(_) => None,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.shape().0
    }

    pub fn hidden_size(&self) -> usize {
        self.shape().1
    }

    fn shape(&self) -> (usize, usize) {
        match &self.table {
            Matrix::Tensor(t) => (t.size(0), t.size(1)),
            Matrix::Half(h) => h.shape(),
            Matrix::Q8(q) => q.shape(),
            Matrix::Packed(p) => p.shape(),
        }
    }

    /// Embed `ids` arranged as `dims` (e.g. `[batch, seq]`).
    pub fn forward_ids(&self, ids: &[u32], dims: &[usize]) -> Tensor {
        let rows = match &self.table {
            Matrix::Tensor(t) => F::embedding(t, ids, dims),
            Matrix::Half(h) => F::half_embedding(h, ids, dims),
            Matrix::Q8(q) => F::q8_embedding(q, ids, dims),
            Matrix::Packed(p) => F::packed_embedding(p, ids, dims),
        };
        match &self.rotation {
            Some(r) => r.rotate(&rows, true),
            None => rows,
        }
    }

    /// Use the table as a tied output projection: `x · Eᵀ` (for a rotated
    /// table `E = E' H S`, so `x · Eᵀ = (H (s ⊙ x)) · E'ᵀ`).
    pub fn attend(&self, x: &Tensor) -> Tensor {
        let rotated;
        let x = match &self.rotation {
            Some(r) => {
                rotated = r.rotate(x, false);
                &rotated
            }
            None => x,
        };
        match &self.table {
            Matrix::Tensor(t) => F::linear(x, t, None),
            Matrix::Half(h) => F::half_linear(x, h),
            Matrix::Q8(q) => F::q8_linear(x, q),
            Matrix::Packed(p) => F::packed_linear(x, p, self.act),
        }
    }
}

impl Module for Embedding {
    fn own_params(&self) -> Vec<Param> {
        let signs = self.rotation.as_ref().map(|r| Param::dense(super::SIGNS, r.signs()));
        self.weight().map(|w| Param::dense(WEIGHT, w)).into_iter().chain(signs).collect()
    }

    fn own_buffers(&self) -> Vec<(String, Buffer)> {
        match &self.table {
            Matrix::Half(h) => vec![(WEIGHT.into(), Buffer::Half(h.clone()))],
            Matrix::Q8(q) => vec![(WEIGHT.into(), Buffer::Q8(q.clone()))],
            Matrix::Packed(p) => vec![(WEIGHT.into(), Buffer::Packed(p.clone()))],
            Matrix::Tensor(_) => Vec::new(),
        }
    }
}

/// Root-mean-square layer normalisation.
pub struct RMSNorm {
    weight: Tensor,
    eps: f32,
}

impl RMSNorm {
    pub fn new(hidden: usize, eps: f32) -> Self {
        Self { weight: Tensor::ones([hidden]).requires_grad_(), eps }
    }

    pub fn from_weight(weight: Tensor, eps: f32) -> Self {
        Self { weight, eps }
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    pub fn eps(&self) -> f32 {
        self.eps
    }
}

impl Module for RMSNorm {
    fn own_params(&self) -> Vec<Param> {
        vec![Param::dense(WEIGHT, &self.weight)]
    }
}

impl Forward for RMSNorm {
    fn forward(&self, x: &Tensor) -> Tensor {
        F::rms_norm(x, &self.weight, self.eps)
    }
}

/// Parameter-free activation functions as modules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    Relu,
    Silu,
    Gelu,
    Tanh,
    Sigmoid,
}

impl Module for Activation {}

impl Forward for Activation {
    fn forward(&self, x: &Tensor) -> Tensor {
        match self {
            Self::Relu => x.relu(),
            Self::Silu => x.silu(),
            Self::Gelu => x.gelu(),
            Self::Tanh => x.tanh(),
            Self::Sigmoid => x.sigmoid(),
        }
    }
}

/// Inverted dropout that is active only in training mode.
pub struct Dropout {
    p: f32,
    training: AtomicBool,
}

impl Dropout {
    pub fn new(p: f32) -> Self {
        Self { p, training: AtomicBool::new(true) }
    }

    pub fn is_training(&self) -> bool {
        self.training.load(Ordering::Relaxed)
    }
}

impl Module for Dropout {
    fn on_mode_change(&self, training: bool) {
        self.training.store(training, Ordering::Relaxed);
    }
}

impl Forward for Dropout {
    fn forward(&self, x: &Tensor) -> Tensor {
        F::dropout(x, self.p, self.is_training())
    }
}

/// Indexed list of sub-modules (`torch.nn.ModuleList`).
pub struct ModuleList<T>(pub Vec<T>);

impl<T> std::ops::Deref for ModuleList<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        &self.0
    }
}

impl<T: Module> Module for ModuleList<T> {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        self.0.iter().enumerate().map(|(i, m)| (i.to_string(), m as &dyn Module)).collect()
    }
}

/// Chain of single-input modules (`torch.nn.Sequential`).
#[derive(Default)]
pub struct Sequential {
    layers: Vec<Box<dyn Forward>>,
}

impl Sequential {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a layer (builder style).
    pub fn push(mut self, layer: impl Forward + 'static) -> Self {
        self.layers.push(Box::new(layer));
        self
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

impl Module for Sequential {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        self.layers.iter().enumerate().map(|(i, m)| (i.to_string(), m.as_ref() as &dyn Module)).collect()
    }
}

impl Forward for Sequential {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.layers.iter().fold(x.clone(), |h, layer| layer.forward(&h))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::Linear;

    #[test]
    fn sequential_names_and_forward() {
        let net = Sequential::new().push(Linear::new(4, 8, true)).push(Activation::Relu).push(Linear::new(8, 2, true));
        let names = net.parameter_names();
        assert_eq!(names, vec!["0.weight", "0.bias", "2.weight", "2.bias"]);
        assert_eq!(net.forward(&Tensor::randn([3, 4])).dims(), &[3, 2]);
    }

    #[test]
    fn dropout_follows_eval_mode() {
        let net = Sequential::new().push(Dropout::new(0.9));
        net.eval();
        let x = Tensor::ones([64]);
        assert_eq!(net.forward(&x).to_vec(), x.to_vec());
    }

    #[test]
    fn tied_packed_head_back_propagates_through_its_table() {
        use crate::quant::{PackedTernary, TernaryLayout};
        // An odd vocabulary of ternary rows with a different scale per 128 columns.
        let (vocab, hidden) = (37, 300);
        let w: Vec<f32> = (0..vocab * hidden).map(|i| [0.5, 0.0, -0.5][(i * 7 + i / 13) % 3] * (1 + (i % hidden) / 128) as f32).collect();
        let table = PackedTernary::from_ternary_groups(&w, vocab, hidden, TernaryLayout::Planar2).unwrap().unwrap();
        assert!(table.block_scales().is_some());
        let head = Embedding::from_matrix(Matrix::Packed(std::sync::Arc::new(table))).with_act_quant(ActQuant::Block);
        let x = Tensor::randn([5, hidden]).requires_grad_();
        let dy = Tensor::randn([5, vocab]);
        head.attend(&x).mul(&dy).sum().backward();
        let want = dy.matmul(&Tensor::from_vec(w, [vocab, hidden]));
        assert!(x.grad().unwrap().allclose(&want, 1e-4, 1e-4));
    }

    #[test]
    fn state_dict_roundtrip_and_freeze() {
        let a = Sequential::new().push(Linear::new(3, 3, true));
        let b = Sequential::new().push(Linear::new(3, 3, true));
        b.load_state_dict(&a.state_dict(), true).unwrap();
        assert_eq!(a.parameters()[0].to_vec(), b.parameters()[0].to_vec());
        b.freeze_except(&|n| n.ends_with("bias"));
        assert_eq!(b.num_trainable_parameters(), 3);
    }
}

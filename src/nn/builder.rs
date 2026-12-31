//! Parameter construction strategies.
//!
//! Models are defined once and built through a [`ParamBuilder`], which decides
//! where every tensor comes from: fresh random initialisation, a packed `.trit`
//! file, a HuggingFace checkpoint, etc. This keeps a single architecture
//! definition for training, inference and conversion.

use std::ops::Range;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::names::WEIGHT;
use super::{join_path, BitLinear, Buffer, HalfLinear, Linear, PackedBitLinear, Param, Projection, Q8Linear};
use crate::kernels::vector::dot;
use crate::kernels::{half, q8};
use crate::quant::{ActQuant, HalfMatrix, PackedTernary, Q8Matrix};
use crate::tensor::Tensor;
use crate::{bail, Result};

/// Initialisation scheme for a new tensor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Init {
    Zeros,
    Ones,
    Constant(f32),
    Normal {
        mean: f32,
        std: f32,
    },
    Uniform {
        lo: f32,
        hi: f32,
    },
    /// `U(-1/sqrt(fan_in), 1/sqrt(fan_in))` (PyTorch's default for `nn.Linear`).
    KaimingUniform {
        fan_in: usize,
    },
}

impl Init {
    pub fn tensor(self, shape: &[usize]) -> Tensor {
        match self {
            Self::Zeros => Tensor::zeros(shape),
            Self::Ones => Tensor::ones(shape),
            Self::Constant(v) => Tensor::full(shape, v),
            Self::Normal { mean, std } => Tensor::normal(shape, mean, std),
            Self::Uniform { lo, hi } => Tensor::uniform(shape, lo, hi),
            Self::KaimingUniform { fan_in } => {
                let bound = 1.0 / (fan_in.max(1) as f32).sqrt();
                Tensor::uniform(shape, -bound, bound)
            }
        }
    }
}

/// Weight representation of a projection layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProjectionKind {
    /// BitNet b1.58 ternary weights (latent `f32` while training, packed for inference).
    #[default]
    Ternary,
    /// Ordinary full-precision weights.
    Dense,
}

/// Everything needed to construct a projection.
#[derive(Debug, Clone, Copy)]
pub struct ProjectionSpec {
    pub in_features: usize,
    pub out_features: usize,
    pub kind: ProjectionKind,
    pub act_quant: ActQuant,
    pub init: Init,
}

impl ProjectionSpec {
    /// `[out, in]`, the shape of the weight matrix.
    pub fn weight_shape(&self) -> [usize; 2] {
        [self.out_features, self.in_features]
    }

    /// Layer around latent (or dense) weights of this spec's kind.
    pub fn latent(&self, weight: Tensor) -> Box<dyn Projection> {
        match self.kind {
            ProjectionKind::Ternary => Box::new(BitLinear::from_weight(weight, self.act_quant)),
            ProjectionKind::Dense => Box::new(Linear::from_parts(weight, None)),
        }
    }

    /// Dense layer around a weight matrix in either precision.
    pub fn dense(&self, weight: Matrix) -> Box<dyn Projection> {
        match weight {
            Matrix::Tensor(t) => self.latent(t),
            Matrix::Half(h) => Box::new(HalfLinear::new(h)),
            Matrix::Q8(q) => Box::new(Q8Linear::new(q)),
            Matrix::Packed(p) => Box::new(PackedBitLinear::from_shared(p, self.act_quant)),
        }
    }

    /// Layer around frozen packed ternary weights.
    pub fn packed(&self, weight: PackedTernary) -> Box<dyn Projection> {
        Box::new(PackedBitLinear::new(weight, self.act_quant))
    }
}

/// A weight matrix: a regular tensor, frozen 16-bit storage, or frozen
/// packed ternary weights (sources that are ternary in groups, e.g. Bonsai).
#[derive(Clone)]
pub enum Matrix {
    Tensor(Tensor),
    Half(Arc<HalfMatrix>),
    Q8(Arc<Q8Matrix>),
    Packed(Arc<PackedTernary>),
}

impl Matrix {
    pub fn shape(&self) -> (usize, usize) {
        match self {
            Self::Tensor(t) => (t.size(0), t.size(1)),
            Self::Half(h) => h.shape(),
            Self::Q8(q) => q.shape(),
            Self::Packed(p) => p.shape(),
        }
    }

    /// `out[i] = row(rows[i]) · x`, one after the other. Packed weights have
    /// kernels for whole products only.
    pub fn dots(&self, rows: Range<usize>, x: &[f32], out: &mut [f32]) {
        let rows = out.iter_mut().zip(rows);
        match self {
            Self::Tensor(t) => {
                let w = t.data();
                rows.for_each(|(o, r)| *o = dot(x, &w[r * x.len()..][..x.len()]))
            }
            Self::Half(h) => rows.for_each(|(o, r)| *o = half::dot(h.half(), x, h.row(r))),
            Self::Q8(m) => rows.for_each(|(o, r)| *o = q8::dot(x, m.row(r), m.row_scales(r))),
            Self::Packed(_) => unreachable!("the layer keeps no packed weights"),
        }
    }

    /// The matrix as the parameter `name` of its module, unless it is frozen.
    pub fn param(&self, name: &str) -> Option<Param> {
        match self {
            Self::Tensor(t) => Some(Param::dense(name, t)),
            Self::Half(_) | Self::Q8(_) | Self::Packed(_) => None,
        }
    }

    /// The matrix as the buffer `name` of its module, if it is frozen.
    pub fn buffer(&self, name: &str) -> Option<(String, Buffer)> {
        let buffer = match self {
            Self::Tensor(_) => return None,
            Self::Half(h) => Buffer::Half(h.clone()),
            Self::Q8(q) => Buffer::Q8(q.clone()),
            Self::Packed(p) => Buffer::Packed(p.clone()),
        };
        Some((name.to_string(), buffer))
    }
}

/// A matrix whose rows are read from its file when they are needed.
pub trait RowTable: Send + Sync {
    fn shape(&self) -> (usize, usize);

    /// Have the operating system start to read `rows`, without waiting.
    fn read_ahead(&self, rows: &[usize]);

    /// Row `row` as `f32`.
    fn read(&self, row: usize, out: &mut [f32]);
}

/// Source of parameters while a model is being constructed.
pub trait ParamBuilder {
    /// A dense tensor at `path` (e.g. `layers.0.input_layernorm.weight`).
    fn tensor(&mut self, path: &str, shape: &[usize], init: Init) -> Result<Tensor>;

    /// A dense `[rows, cols]` matrix that may stay in 16-bit storage when it
    /// is frozen (inference); by default a regular tensor.
    fn matrix(&mut self, path: &str, shape: [usize; 2], init: Init) -> Result<Matrix> {
        Ok(Matrix::Tensor(self.tensor(path, &shape, init)?))
    }

    /// A factor of a LoRA adapter (`[rows, cols]`): frozen 16-bit storage
    /// when a model is loaded for inference from a source that stores it so,
    /// otherwise (by default) a regular tensor.
    fn adapter(&mut self, path: &str, shape: [usize; 2], init: Init) -> Result<Matrix> {
        Ok(Matrix::Tensor(self.tensor(path, &shape, init)?))
    }

    /// A projection whose weight lives at `{path}.weight`.
    fn projection(&mut self, path: &str, spec: &ProjectionSpec) -> Result<Box<dyn Projection>> {
        Ok(spec.latent(self.tensor(&join_path(path, WEIGHT), &spec.weight_shape(), spec.init)?))
    }

    /// The rows `[rows, cols]` of a frozen table too large to load, which
    /// may be followed by unused ones. By default there are none: such
    /// tables only come with the files of a trained model.
    fn table(&mut self, path: &str, _shape: [usize; 2]) -> Result<Arc<dyn RowTable>> {
        bail!(Config, "the table '{path}' can only be read from the file of a trained model")
    }

    /// A frozen tensor that only some checkpoints carry (e.g. rotation signs);
    /// `None` when absent. Fresh models have none.
    fn optional(&mut self, _path: &str, _shape: &[usize]) -> Result<Option<Tensor>> {
        Ok(None)
    }
}

/// Builds freshly initialised, trainable parameters.
#[derive(Debug, Default, Clone, Copy)]
pub struct InitBuilder;

impl ParamBuilder for InitBuilder {
    fn tensor(&mut self, _path: &str, shape: &[usize], init: Init) -> Result<Tensor> {
        Ok(init.tensor(shape).requires_grad_())
    }
}

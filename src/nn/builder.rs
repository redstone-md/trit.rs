//! Parameter construction strategies.
//!
//! Models are defined once and built through a [`ParamBuilder`], which decides
//! where every tensor comes from: fresh random initialisation, a packed `.trit`
//! file, a HuggingFace checkpoint, etc. This keeps a single architecture
//! definition for training, inference and conversion.

use serde::{Deserialize, Serialize};

use super::{BitLinear, Linear, Projection};
use crate::tensor::Tensor;
use crate::Result;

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
    pub quantize_activations: bool,
    pub init: Init,
}

/// Source of parameters while a model is being constructed.
pub trait ParamBuilder {
    /// A dense tensor at `path` (e.g. `layers.0.input_layernorm.weight`).
    fn tensor(&mut self, path: &str, shape: &[usize], init: Init) -> Result<Tensor>;

    /// A projection whose weight lives at `{path}.weight`.
    fn projection(&mut self, path: &str, spec: &ProjectionSpec) -> Result<Box<dyn Projection>> {
        let weight = self.tensor(&format!("{path}.weight"), &[spec.out_features, spec.in_features], spec.init)?;
        Ok(match spec.kind {
            ProjectionKind::Ternary => Box::new(BitLinear::from_weight(weight, spec.quantize_activations)),
            ProjectionKind::Dense => Box::new(Linear::from_parts(weight, None)),
        })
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

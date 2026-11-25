//! Low-rank adaptation of any projection.

use serde::{Deserialize, Serialize};

use super::builder::{Init, InitBuilder, ParamBuilder};
use super::functional as F;
use super::names::{LORA_A, LORA_B};
use super::{join_path, Forward, Module, Param, Projection};
use crate::tensor::Tensor;
use crate::Result;

/// LoRA hyper-parameters. Part of the model config, so an adapted model can be
/// rebuilt from any checkpoint or `.trit` file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraConfig {
    pub rank: usize,
    pub alpha: f32,
    /// Projection names to adapt (e.g. `q_proj`, `v_proj`); empty = all.
    #[serde(default)]
    pub targets: Vec<String>,
}

impl LoraConfig {
    pub fn scale(&self) -> f32 {
        self.alpha / self.rank as f32
    }

    /// Whether the projection at `path` (e.g. `layers.3.self_attn.q_proj`) is adapted.
    pub fn applies_to(&self, path: &str) -> bool {
        let leaf = path.rsplit('.').next().unwrap_or(path);
        self.targets.is_empty() || self.targets.iter().any(|t| t == leaf || t == path)
    }

    /// Whether a parameter name belongs to an adapter.
    pub fn is_adapter_param(name: &str) -> bool {
        matches!(name.rsplit('.').next(), Some(LORA_A | LORA_B))
    }
}

impl Default for LoraConfig {
    fn default() -> Self {
        use crate::models::names::{K_PROJ, O_PROJ, Q_PROJ, V_PROJ};
        Self { rank: 8, alpha: 16.0, targets: [Q_PROJ, K_PROJ, V_PROJ, O_PROJ].map(String::from).to_vec() }
    }
}

/// `y = base(x) + (alpha / r) · (x Aᵀ) Bᵀ` with `A: [r, in]`, `B: [out, r]`.
///
/// `B` starts at zero, so a freshly adapted model reproduces the base exactly.
/// The base keeps its parameter names (the adapter is transparent in paths).
pub struct LoRA {
    base: Box<dyn Projection>,
    lora_a: Tensor,
    lora_b: Tensor,
    scale: f32,
}

impl LoRA {
    pub fn new(base: Box<dyn Projection>, rank: usize, alpha: f32) -> Self {
        let cfg = LoraConfig { rank, alpha, targets: Vec::new() };
        Self::build(base, "", &cfg, &mut InitBuilder).expect("fresh initialisation cannot fail")
    }

    /// Adapt `base` with adapter tensors obtained from `builder` at `path`.
    pub fn build(base: Box<dyn Projection>, path: &str, cfg: &LoraConfig, builder: &mut dyn ParamBuilder) -> Result<Self> {
        let (inp, out) = (base.in_features(), base.out_features());
        let a = builder.tensor(&join_path(path, LORA_A), &[cfg.rank, inp], Init::KaimingUniform { fan_in: inp })?;
        let b = builder.tensor(&join_path(path, LORA_B), &[out, cfg.rank], Init::Zeros)?;
        Ok(Self::from_parts(base, a, b, cfg.scale()))
    }

    pub fn from_parts(base: Box<dyn Projection>, lora_a: Tensor, lora_b: Tensor, scale: f32) -> Self {
        assert_eq!(lora_a.size(1), base.in_features(), "lora_a must be [rank, in]");
        assert_eq!(lora_b.size(0), base.out_features(), "lora_b must be [out, rank]");
        Self { base, lora_a, lora_b, scale }
    }

    pub fn base(&self) -> &dyn Projection {
        self.base.as_ref()
    }
}

impl Module for LoRA {
    fn own_params(&self) -> Vec<Param> {
        vec![Param::dense(LORA_A, &self.lora_a), Param::dense(LORA_B, &self.lora_b)]
    }

    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![(String::new(), self.base.as_ref() as &dyn Module)]
    }
}

impl Forward for LoRA {
    fn forward(&self, x: &Tensor) -> Tensor {
        let low = F::linear(&F::linear(x, &self.lora_a, None), &self.lora_b, None);
        self.base.forward(x).add(&low.mul_scalar(self.scale))
    }
}

impl Projection for LoRA {
    fn in_features(&self) -> usize {
        self.base.in_features()
    }

    fn out_features(&self) -> usize {
        self.base.out_features()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::BitLinear;

    #[test]
    fn fresh_adapter_is_identity_and_trains() {
        crate::rng::manual_seed(1);
        let base = BitLinear::new(6, 4, false);
        let x = Tensor::randn([2, 6]);
        let reference = base.forward(&x);
        let lora = LoRA::new(Box::new(base), 2, 4.0);
        assert!(lora.forward(&x).allclose(&reference, 1e-6, 1e-6));

        let names = lora.parameter_names();
        assert_eq!(names, vec!["lora_a", "lora_b", "weight"]);
        lora.freeze_except(&LoraConfig::is_adapter_param);
        assert_eq!(lora.num_trainable_parameters(), 2 * 6 + 4 * 2);

        lora.forward(&x).sum().backward();
        assert!(lora.lora_b.grad().is_some());
        assert!(lora.base.parameters()[0].grad().is_none());
    }

    #[test]
    fn target_matching() {
        let cfg = LoraConfig { rank: 4, alpha: 8.0, targets: vec!["q_proj".into()] };
        assert!(cfg.applies_to("layers.0.self_attn.q_proj"));
        assert!(!cfg.applies_to("layers.0.self_attn.k_proj"));
        assert_eq!(cfg.scale(), 2.0);
    }
}

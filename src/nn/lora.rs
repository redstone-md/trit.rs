//! Low-rank adaptation of any projection.

use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Serialize};

use super::builder::{Init, InitBuilder, ParamBuilder};
use super::functional as F;
use super::names::{LORA_A, LORA_B};
use super::{join_path, Forward, Module, Param, Projection};
use crate::tensor::Tensor;
use crate::{bail, Result};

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
        self.targets.is_empty() || self.targets.iter().any(|t| names_projection(t, path))
    }

    /// Fails unless every target names at least one of `projections` (the
    /// paths of a model's projections); the error lists the valid names.
    pub fn check_targets(&self, projections: &[String]) -> Result<()> {
        let unknown: Vec<&str> =
            self.targets.iter().filter(|t| !projections.iter().any(|p| names_projection(t, p))).map(String::as_str).collect();
        if unknown.is_empty() {
            return Ok(());
        }
        let mut valid: Vec<&str> = Vec::new();
        for leaf in projections.iter().map(|p| leaf_name(p)) {
            if !valid.contains(&leaf) {
                valid.push(leaf);
            }
        }
        bail!(Config, "LoRA target(s) {unknown:?} match no projection of this model; its projections are: {}", valid.join(", "))
    }

    /// Whether `other` describes the same adapters: rank, alpha and set of targets.
    pub fn same_adapters(&self, other: &Self) -> bool {
        fn targets(c: &LoraConfig) -> BTreeSet<&str> {
            c.targets.iter().map(String::as_str).collect()
        }
        self.rank == other.rank && self.alpha == other.alpha && targets(self) == targets(other)
    }

    /// Whether a parameter name belongs to an adapter.
    pub fn is_adapter_param(name: &str) -> bool {
        matches!(name.rsplit('.').next(), Some(LORA_A | LORA_B))
    }
}

impl fmt::Display for LoraConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let targets = if self.targets.is_empty() { "all projections".to_string() } else { self.targets.join(",") };
        write!(f, "rank {}, alpha {} on {targets}", self.rank, self.alpha)
    }
}

/// Last component of a parameter path.
fn leaf_name(path: &str) -> &str {
    path.rsplit('.').next().unwrap_or(path)
}

/// Whether a LoRA target names the projection at `path` (by leaf or full path).
fn names_projection(target: &str, path: &str) -> bool {
    target == leaf_name(path) || target == path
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

    #[test]
    fn unknown_targets_are_reported() {
        let paths = ["layers.0.self_attn.q_proj", "layers.0.self_attn.k_proj", "layers.1.self_attn.q_proj"].map(String::from);
        let cfg = |targets: &[&str]| LoraConfig { rank: 4, alpha: 8.0, targets: targets.iter().map(|t| t.to_string()).collect() };
        assert!(cfg(&["q_proj", "layers.0.self_attn.k_proj"]).check_targets(&paths).is_ok());
        assert!(cfg(&[]).check_targets(&paths).is_ok());
        let err = cfg(&["q_proj", "foo", " k_proj"]).check_targets(&paths).unwrap_err().to_string();
        assert!(err.contains(r#"["foo", " k_proj"]"#) && err.ends_with("projections are: q_proj, k_proj"), "{err}");
    }

    #[test]
    fn same_adapters_ignores_target_order() {
        let cfg = |rank, alpha, targets: &[&str]| LoraConfig { rank, alpha, targets: targets.iter().map(|t| t.to_string()).collect() };
        assert!(cfg(8, 16.0, &["q_proj", "v_proj"]).same_adapters(&cfg(8, 16.0, &["v_proj", "q_proj"])));
        assert!(!cfg(8, 16.0, &["q_proj", "v_proj"]).same_adapters(&cfg(8, 16.0, &["o_proj"])));
        assert!(!cfg(8, 16.0, &["q_proj"]).same_adapters(&cfg(4, 16.0, &["q_proj"])));
        assert!(!cfg(8, 16.0, &["q_proj"]).same_adapters(&cfg(8, 8.0, &["q_proj"])));
    }
}

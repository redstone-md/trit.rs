//! Low-rank adaptation of any projection.

use std::collections::BTreeSet;
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use super::builder::{Init, InitBuilder, ParamBuilder};
use super::functional as F;
use super::names::{LORA_A, LORA_B};
use super::{join_path, Forward, Module, Param, Projection};
use crate::models::names::LAYERS;
use crate::tensor::Tensor;
use crate::{bail, Result, TritError};

/// LoRA hyper-parameters. Part of the model config, so an adapted model can be
/// rebuilt from any checkpoint or `.trit` file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraConfig {
    pub rank: usize,
    pub alpha: f32,
    /// Projection names to adapt (e.g. `q_proj`, `v_proj`); empty = all.
    #[serde(default)]
    pub targets: Vec<String>,
    /// Decoder layers whose projections are adapted; `None` = every layer.
    /// Layers below the first adapted one need no gradient, so training
    /// records no autograd graph for them and skips their backward pass.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layers: Option<LayerRange>,
}

impl LoraConfig {
    pub fn scale(&self) -> f32 {
        self.alpha / self.rank as f32
    }

    /// Whether the projection at `path` (e.g. `layers.3.self_attn.q_proj`) is
    /// adapted. With a layer range only projections of the decoder layers
    /// (`layers.N.…`) in it are.
    pub fn applies_to(&self, path: &str) -> bool {
        let target = self.targets.is_empty() || self.targets.iter().any(|t| names_projection(t, path));
        target && self.in_layers(path)
    }

    /// Whether the projection at `path` lies in the layer range (any does
    /// without one).
    fn in_layers(&self, path: &str) -> bool {
        self.layers.is_none_or(|range| layer_of(path).is_some_and(|layer| range.contains(layer)))
    }

    /// The lowest adapted decoder layer (0 without a layer range).
    pub fn first_layer(&self) -> usize {
        self.layers.map_or(0, |range| range.start)
    }

    /// Fails unless every target names at least one of `projections` (the
    /// paths of a model's projections) in the layer range; the error lists
    /// the valid names.
    pub fn check_targets(&self, projections: &[String]) -> Result<()> {
        let adaptable: Vec<&String> = projections.iter().filter(|p| self.in_layers(p)).collect();
        let unknown: Vec<&str> =
            self.targets.iter().filter(|t| !adaptable.iter().any(|p| names_projection(t, p))).map(String::as_str).collect();
        if unknown.is_empty() {
            return Ok(());
        }
        let mut valid: Vec<&str> = Vec::new();
        for leaf in adaptable.iter().map(|p| leaf_name(p)) {
            if !valid.contains(&leaf) {
                valid.push(leaf);
            }
        }
        let scope = self.layers.map(|r| format!(" in layers {r}")).unwrap_or_default();
        bail!(Config, "LoRA target(s) {unknown:?} match no projection of this model{scope}; its projections are: {}", valid.join(", "))
    }

    /// Whether `other` describes the same adapters: rank, alpha, set of
    /// targets and layer range.
    pub fn same_adapters(&self, other: &Self) -> bool {
        fn targets(c: &LoraConfig) -> BTreeSet<&str> {
            c.targets.iter().map(String::as_str).collect()
        }
        self.rank == other.rank && self.alpha == other.alpha && targets(self) == targets(other) && self.layers == other.layers
    }

    /// Whether a parameter name belongs to an adapter.
    pub fn is_adapter_param(name: &str) -> bool {
        matches!(name.rsplit('.').next(), Some(LORA_A | LORA_B))
    }
}

impl fmt::Display for LoraConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let targets = if self.targets.is_empty() { "all projections".to_string() } else { self.targets.join(",") };
        write!(f, "rank {}, alpha {} on {targets}", self.rank, self.alpha)?;
        match self.layers {
            Some(range) => write!(f, " of layers {range}"),
            None => Ok(()),
        }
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
        Self { rank: 8, alpha: 16.0, targets: [Q_PROJ, K_PROJ, V_PROJ, O_PROJ].map(String::from).to_vec(), layers: None }
    }
}

/// Index of the decoder layer that the module at `path` belongs to (`layers.N.…`).
fn layer_of(path: &str) -> Option<usize> {
    path.strip_prefix(LAYERS)?.strip_prefix('.')?.split('.').next()?.parse().ok()
}

/// A range of decoder layers: `start..end`, `start..` (to the last layer),
/// `..end` or a single layer `N`. Stored in configs as that text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct LayerRange {
    /// First layer of the range.
    pub start: usize,
    /// Exclusive end; `None` runs to the last layer.
    pub end: Option<usize>,
}

impl LayerRange {
    /// Whether decoder layer `layer` lies in the range.
    pub fn contains(&self, layer: usize) -> bool {
        layer >= self.start && self.end.is_none_or(|end| layer < end)
    }
}

impl FromStr for LayerRange {
    type Err = TritError;

    fn from_str(text: &str) -> Result<Self> {
        let number = |t: &str| {
            t.trim().parse::<usize>().map_err(|_| TritError::config(format!("invalid layer range '{text}' (e.g. 14.., ..8, 4..12, 3)")))
        };
        let bound = |t: &str| if t.trim().is_empty() { Ok(None) } else { number(t).map(Some) };
        let range = match text.split_once("..") {
            Some((start, end)) => Self { start: bound(start)?.unwrap_or(0), end: bound(end)? },
            None => {
                let layer = number(text)?;
                let end = layer.checked_add(1).ok_or_else(|| TritError::config(format!("layer {layer} is out of range")))?;
                Self { start: layer, end: Some(end) }
            }
        };
        if range.end.is_some_and(|end| end <= range.start) {
            bail!(Config, "layer range '{text}' is empty");
        }
        Ok(range)
    }
}

impl fmt::Display for LayerRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.end {
            Some(end) if self.start.checked_add(1) == Some(end) => write!(f, "{}", self.start),
            Some(end) => write!(f, "{}..{end}", self.start),
            None => write!(f, "{}..", self.start),
        }
    }
}

impl TryFrom<String> for LayerRange {
    type Error = TritError;

    fn try_from(text: String) -> Result<Self> {
        text.parse()
    }
}

impl From<LayerRange> for String {
    fn from(range: LayerRange) -> Self {
        range.to_string()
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
        let cfg = LoraConfig { rank, alpha, targets: Vec::new(), layers: None };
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
        let cfg = LoraConfig { rank: 4, alpha: 8.0, targets: vec!["q_proj".into()], layers: None };
        assert!(cfg.applies_to("layers.0.self_attn.q_proj"));
        assert!(!cfg.applies_to("layers.0.self_attn.k_proj"));
        assert_eq!(cfg.scale(), 2.0);
        assert_eq!(cfg.first_layer(), 0);
    }

    #[test]
    fn layer_ranges_select_decoder_layers() {
        let cfg = LoraConfig { layers: Some("2..4".parse().unwrap()), targets: Vec::new(), ..LoraConfig::default() };
        assert!(cfg.applies_to("layers.2.self_attn.q_proj") && cfg.applies_to("layers.3.mlp.down_proj"));
        assert!(!cfg.applies_to("layers.1.self_attn.q_proj") && !cfg.applies_to("layers.4.self_attn.q_proj"));
        assert!(!cfg.applies_to("lm_head") && !cfg.applies_to("mtp.layers.2.self_attn.q_proj"));
        assert_eq!(cfg.first_layer(), 2);

        for (text, start, end, shown) in
            [("14..", 14, None, "14.."), ("..8", 0, Some(8), "0..8"), ("4..12", 4, Some(12), "4..12"), (" 3 ", 3, Some(4), "3")]
        {
            let range: LayerRange = text.parse().unwrap();
            assert_eq!((range.start, range.end, range.to_string().as_str()), (start, end, shown), "{text}");
            assert_eq!(shown.parse::<LayerRange>().unwrap(), range);
        }
        let huge = usize::MAX.to_string();
        for bad in ["", "x", "4..2", "3..3", "1..2..3", "-1..", &huge, "18446744073709551616.."] {
            assert!(bad.parse::<LayerRange>().is_err(), "{bad}");
        }
        // A single layer needs an exclusive end past it; an open range does not.
        let err = huge.parse::<LayerRange>().unwrap_err().to_string();
        assert!(err.contains("out of range"), "{err}");
        assert_eq!(format!("{huge}..").parse::<LayerRange>().unwrap(), LayerRange { start: usize::MAX, end: None });
    }

    #[test]
    fn layer_range_round_trips_through_config_json() {
        let cfg = LoraConfig { layers: Some("14..".parse().unwrap()), ..LoraConfig::default() };
        let json = serde_json::to_string(&cfg).unwrap();
        assert!(json.contains(r#""layers":"14..""#), "{json}");
        assert_eq!(serde_json::from_str::<LoraConfig>(&json).unwrap(), cfg);
        // Configs written before layer ranges existed, and those without one, have no such key.
        let all: LoraConfig = serde_json::from_str(r#"{"rank":8,"alpha":16.0,"targets":["q_proj"]}"#).unwrap();
        assert_eq!(all.layers, None);
        assert!(!serde_json::to_string(&all).unwrap().contains("layers"));
        for bad in ["9..1", "18446744073709551615"] {
            assert!(serde_json::from_str::<LoraConfig>(&format!(r#"{{"rank":8,"alpha":16.0,"layers":"{bad}"}}"#)).is_err(), "{bad}");
        }
    }

    #[test]
    fn unknown_targets_are_reported() {
        let paths = ["layers.0.self_attn.q_proj", "layers.0.self_attn.k_proj", "layers.1.self_attn.q_proj"].map(String::from);
        let cfg =
            |targets: &[&str]| LoraConfig { rank: 4, alpha: 8.0, targets: targets.iter().map(|t| t.to_string()).collect(), layers: None };
        assert!(cfg(&["q_proj", "layers.0.self_attn.k_proj"]).check_targets(&paths).is_ok());
        assert!(cfg(&[]).check_targets(&paths).is_ok());
        let err = cfg(&["q_proj", "foo", " k_proj"]).check_targets(&paths).unwrap_err().to_string();
        assert!(err.contains(r#"["foo", " k_proj"]"#) && err.ends_with("projections are: q_proj, k_proj"), "{err}");

        // Only projections in the layer range count: the head and a layer
        // outside it would silently stay unadapted.
        let paths = ["layers.0.self_attn.k_proj", "layers.1.self_attn.q_proj", "lm_head"].map(String::from);
        let ranged = |targets: &[&str]| LoraConfig { layers: Some("1..".parse().unwrap()), ..cfg(targets) };
        assert!(ranged(&["q_proj"]).check_targets(&paths).is_ok());
        for target in ["lm_head", "k_proj"] {
            let err = ranged(&["q_proj", target]).check_targets(&paths).unwrap_err().to_string();
            assert!(
                err.contains(&format!(r#"["{target}"] match no projection of this model in layers 1..; its projections are: q_proj"#)),
                "{err}"
            );
        }
    }

    #[test]
    fn same_adapters_ignores_target_order() {
        let cfg = |rank, alpha, targets: &[&str]| LoraConfig {
            rank,
            alpha,
            targets: targets.iter().map(|t| t.to_string()).collect(),
            layers: None,
        };
        assert!(cfg(8, 16.0, &["q_proj", "v_proj"]).same_adapters(&cfg(8, 16.0, &["v_proj", "q_proj"])));
        assert!(!cfg(8, 16.0, &["q_proj", "v_proj"]).same_adapters(&cfg(8, 16.0, &["o_proj"])));
        assert!(!cfg(8, 16.0, &["q_proj"]).same_adapters(&cfg(4, 16.0, &["q_proj"])));
        assert!(!cfg(8, 16.0, &["q_proj"]).same_adapters(&cfg(8, 8.0, &["q_proj"])));
        let upper = LoraConfig { layers: Some("2..".parse().unwrap()), ..cfg(8, 16.0, &["q_proj"]) };
        assert!(!upper.same_adapters(&cfg(8, 16.0, &["q_proj"])) && upper.same_adapters(&upper.clone()));
        assert_eq!(upper.to_string(), "rank 8, alpha 16 on q_proj of layers 2..");
    }
}

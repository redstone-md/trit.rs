//! Low-rank adaptation of any projection.

use std::collections::BTreeSet;
use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLockReadGuard};

use serde::{Deserialize, Serialize};

use super::builder::{Init, InitBuilder, Matrix, ParamBuilder};
use super::functional as F;
use super::names::{LORA_A, LORA_B};
use super::{join_path, Buffer, Forward, Module, Param, Projection, Rotation};
use crate::kernels::low_rank::{self, Rows};
use crate::models::names::LAYERS;
use crate::quant::{ActQuant, HalfMatrix, PackedTernary};
use crate::tensor::{will_record, Tensor};
use crate::{bail, Result, TritError};

/// LoRA hyper-parameters. Part of the model config, so an adapted model can be
/// rebuilt from any checkpoint or `.trit` file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraConfig {
    pub rank: usize,
    #[serde(deserialize_with = "narrowed")]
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

/// An `f32` read as the `f64` a file holds, so that one beyond the range of
/// an `f32` (1e39) reads as infinite, which [`LoraConfig::validate`] names,
/// rather than as a number out of range somewhere in the file.
fn narrowed<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<f32, D::Error> {
    f64::deserialize(d).map(|x| x as f32)
}

impl LoraConfig {
    pub fn scale(&self) -> f32 {
        self.alpha / self.rank as f32
    }

    /// Largest rank: far above any useful one (a rank as large as a
    /// projection's width is no longer low), and small enough that the sizes
    /// of adapters cannot overflow.
    pub const MAX_RANK: usize = 1 << 16;

    /// Fails unless the settings describe adapters: a rank from 1 to
    /// [`LoraConfig::MAX_RANK`] and a finite alpha. An infinite alpha (1e39
    /// in a file reads as one in `f32`) makes every gradient NaN, and files
    /// saved with it store `"alpha": null`, which none reads back.
    pub fn validate(&self) -> Result<()> {
        if self.rank == 0 {
            bail!(Config, "LoRA settings of rank 0; an adapter has rank 1 or more");
        }
        if self.rank > Self::MAX_RANK {
            bail!(Config, "LoRA settings of rank {}; the rank is at most {}", self.rank, Self::MAX_RANK);
        }
        if !self.alpha.is_finite() {
            bail!(Config, "LoRA settings with alpha {}; alpha must be a finite number", self.alpha);
        }
        Ok(())
    }

    /// [`LoraConfig::targets`] of the projection names given (trimmed, as
    /// `q_proj, v_proj` splits into): `all` among them means every
    /// projection, which no name stands for.
    pub fn targets_from<S: AsRef<str>>(names: &[S]) -> Vec<String> {
        let names: Vec<&str> = names.iter().map(|n| n.as_ref().trim()).collect();
        if names.contains(&"all") {
            return Vec::new();
        }
        names.into_iter().map(String::from).collect()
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

/// One factor of a low-rank update: a trainable tensor, or frozen 16-bit
/// storage (adapters loaded for inference, used as stored).
enum Factor {
    Tensor(Tensor),
    Half(Arc<HalfMatrix>),
}

impl Factor {
    /// The factor at `path` of a matrix from a [`ParamBuilder`].
    fn new(matrix: Matrix, path: &str) -> Result<Self> {
        match matrix {
            Matrix::Tensor(t) => Ok(Self::Tensor(t)),
            Matrix::Half(h) => Ok(Self::Half(h)),
            Matrix::Q8(_) | Matrix::Packed(_) => bail!(Format, "LoRA tensor '{path}' must hold floating-point values"),
        }
    }

    /// `[rows, cols]`.
    fn shape(&self) -> [usize; 2] {
        match self {
            Self::Tensor(t) => [t.size(0), t.size(1)],
            Self::Half(h) => [h.rows(), h.cols()],
        }
    }

    /// `x · selfᵀ`, recorded for autograd.
    fn linear(&self, x: &Tensor) -> Tensor {
        match self {
            Self::Tensor(t) => F::linear(x, t, None),
            Self::Half(h) => F::half_linear(x, h),
        }
    }

    /// The values of the factor, held for reading.
    fn read(&self) -> FactorData<'_> {
        match self {
            Self::Tensor(t) => FactorData::F32(t.data()),
            Self::Half(h) => FactorData::Half(h),
        }
    }

    fn trainable(&self) -> Option<&Tensor> {
        match self {
            Self::Tensor(t) => Some(t),
            Self::Half(_) => None,
        }
    }

    /// The factor as a parameter or as a buffer, under `name`.
    fn param(&self, name: &str) -> Option<Param> {
        match self {
            Self::Tensor(t) => Some(Param::dense(name, t)),
            Self::Half(_) => None,
        }
    }

    fn buffer(&self, name: &str) -> Option<(String, Buffer)> {
        match self {
            Self::Tensor(_) => None,
            Self::Half(h) => Some((name.to_string(), Buffer::Half(h.clone()))),
        }
    }
}

/// The values of a [`Factor`] while they are read.
enum FactorData<'a> {
    F32(RwLockReadGuard<'a, Vec<f32>>),
    Half(&'a HalfMatrix),
}

impl FactorData<'_> {
    fn rows(&self) -> Rows<'_> {
        match self {
            Self::F32(v) => Rows::F32(v),
            Self::Half(h) => Rows::Half(h),
        }
    }
}

/// The low-rank update `scale · (x Aᵀ) Bᵀ` of an adapted projection, with
/// `A: [r, in]` and `B: [out, r]`.
pub struct LowRank {
    a: Factor,
    b: Factor,
    scale: f32,
}

impl LowRank {
    fn new(a: Factor, b: Factor, scale: f32) -> Self {
        assert_eq!(a.shape()[0], b.shape()[1], "lora_a must be [rank, in] and lora_b [out, rank]");
        Self { a, b, scale }
    }

    /// `y + scale · (x Aᵀ) Bᵀ`: the output of the adapted projection whose
    /// frozen base maps `x` to `y`. Outside of autograd (at inference) the
    /// products run in the parallel [`low_rank`] kernel, which computes the
    /// same values.
    pub fn add_to(&self, x: &Tensor, y: &Tensor) -> Tensor {
        let mut y = y.clone();
        Self::add_all(x, vec![(self, &mut y)]);
        y
    }

    /// [`add_to`](Self::add_to) for the outputs `y` of several projections
    /// of the same input `x`, each replaced by its adapted output. At
    /// inference the updates run in the same parallel loops of the kernel.
    pub fn add_all(x: &Tensor, mut updates: Vec<(&LowRank, &mut Tensor)>) {
        updates.retain_mut(|(update, y)| {
            let trainable = [&update.a, &update.b].into_iter().filter_map(Factor::trainable);
            if !will_record(trainable.chain([x, &**y])) {
                return true;
            }
            let low = update.b.linear(&update.a.linear(x));
            **y = y.add(&low.mul_scalar(update.scale));
            false
        });
        let Some((first, _)) = updates.first() else { return };
        let tokens = x.numel() / first.a.shape()[1];
        let factors: Vec<_> = updates.iter().map(|(update, _)| (update.a.read(), update.b.read(), update.scale)).collect();
        let mut outputs: Vec<Vec<f32>> = updates.iter().map(|(_, y)| y.to_vec()).collect();
        let mut work: Vec<_> = factors
            .iter()
            .zip(&mut outputs)
            .map(|((a, b, scale), out)| (low_rank::Update { a: a.rows(), b: b.rows(), scale: *scale }, out.as_mut_slice()))
            .collect();
        low_rank::add_low_rank(&x.data(), tokens, &mut work);
        for ((_, y), out) in updates.into_iter().zip(outputs) {
            *y = Tensor::from_vec(out, y.dims().to_vec());
        }
    }
}

/// `y = base(x) + (alpha / r) · (x Aᵀ) Bᵀ` with `A: [r, in]`, `B: [out, r]`.
///
/// `B` starts at zero, so a freshly adapted model reproduces the base exactly.
/// The base keeps its parameter names (the adapter is transparent in paths).
/// Switched off, it is its base in every respect, fused kernels included
/// (see [`Transformer::with_adapters_off`]).
///
/// [`Transformer::with_adapters_off`]: crate::models::Transformer::with_adapters_off
pub struct LoRA {
    base: Box<dyn Projection>,
    update: LowRank,
    /// The update applies (on unless switched off).
    enabled: AtomicBool,
}

impl LoRA {
    pub fn new(base: Box<dyn Projection>, rank: usize, alpha: f32) -> Self {
        let cfg = LoraConfig { rank, alpha, targets: Vec::new(), layers: None };
        Self::build(base, "", &cfg, &mut InitBuilder).expect("fresh initialisation cannot fail")
    }

    /// Adapt `base` with adapter tensors obtained from `builder` at `path`
    /// (see [`ParamBuilder::adapter`]).
    pub fn build(base: Box<dyn Projection>, path: &str, cfg: &LoraConfig, builder: &mut dyn ParamBuilder) -> Result<Self> {
        let (inp, out) = (base.in_features(), base.out_features());
        let (a_path, b_path) = (join_path(path, LORA_A), join_path(path, LORA_B));
        let a = Factor::new(builder.adapter(&a_path, [cfg.rank, inp], Init::KaimingUniform { fan_in: inp })?, &a_path)?;
        let b = Factor::new(builder.adapter(&b_path, [out, cfg.rank], Init::Zeros)?, &b_path)?;
        Ok(Self::of(base, LowRank::new(a, b, cfg.scale())))
    }

    pub fn from_parts(base: Box<dyn Projection>, lora_a: Tensor, lora_b: Tensor, scale: f32) -> Self {
        assert_eq!(lora_a.size(1), base.in_features(), "lora_a must be [rank, in]");
        assert_eq!(lora_b.size(0), base.out_features(), "lora_b must be [out, rank]");
        Self::of(base, LowRank::new(Factor::Tensor(lora_a), Factor::Tensor(lora_b), scale))
    }

    /// `base` adapted by `update`, switched on.
    fn of(base: Box<dyn Projection>, update: LowRank) -> Self {
        Self { base, update, enabled: AtomicBool::new(true) }
    }

    pub fn base(&self) -> &dyn Projection {
        self.base.as_ref()
    }

    /// Whether the update applies.
    pub fn is_enabled(&self) -> bool {
        // The flag is set on the thread that then runs the forward pass, and
        // rayon's hand-off orders it for the tasks that pass spawns.
        self.enabled.load(Ordering::Relaxed)
    }
}

impl Module for LoRA {
    fn own_params(&self) -> Vec<Param> {
        [self.update.a.param(LORA_A), self.update.b.param(LORA_B)].into_iter().flatten().collect()
    }

    fn own_buffers(&self) -> Vec<(String, Buffer)> {
        [self.update.a.buffer(LORA_A), self.update.b.buffer(LORA_B)].into_iter().flatten().collect()
    }

    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![(String::new(), self.base.as_ref() as &dyn Module)]
    }

    fn on_adapter_switch(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Relaxed);
    }
}

impl Forward for LoRA {
    fn forward(&self, x: &Tensor) -> Tensor {
        let y = self.base.forward(x);
        if self.is_enabled() {
            self.update.add_to(x, &y)
        } else {
            y
        }
    }
}

impl Projection for LoRA {
    fn in_features(&self) -> usize {
        self.base.in_features()
    }

    fn out_features(&self) -> usize {
        self.base.out_features()
    }

    // Switched off, the projection is its base in every hook, so that
    // `project_all` fuses it as it fuses the base.
    fn packed_int8(&self) -> Option<(&Arc<PackedTernary>, ActQuant)> {
        if self.is_enabled() {
            None
        } else {
            self.base.packed_int8()
        }
    }

    fn rotation(&self) -> Option<(&Rotation, &dyn Projection)> {
        if self.is_enabled() {
            None
        } else {
            self.base.rotation()
        }
    }

    fn low_rank(&self) -> Option<(&dyn Projection, &LowRank)> {
        self.is_enabled().then(|| (self.base.as_ref(), &self.update))
    }
}

#[cfg(test)]
mod tests;

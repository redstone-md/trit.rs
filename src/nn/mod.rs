//! Neural-network building blocks (`torch.nn` analogue).
//!
//! Every layer implements [`Module`], which exposes its own parameters and
//! children; all tree-wide functionality (named parameters, `state_dict`,
//! freezing, train/eval mode) is provided once by the trait.

pub mod builder;
pub mod functional;
mod layers;
mod linear;
mod lora;
mod rope;
mod rotation;
mod shortlist;

use std::collections::BTreeMap;
use std::sync::Arc;

pub use builder::{Init, InitBuilder, Matrix, ParamBuilder, ProjectionKind, ProjectionSpec, RowTable};
pub use layers::{Activation, Dropout, Embedding, ModuleList, RMSNorm, Sequential};
pub use linear::{BitLinear, CodebookLinear, DenseWeight, FrozenLinear, HalfLinear, Linear, PackedBitLinear, Q8Linear};
pub use lora::{LayerRange, LoRA, LoraConfig, LowRank};
pub use rope::{Mrope, Positions, RopeScaling, RotaryEmbedding};
pub use rotation::{RotatedProjection, Rotation, SIGNS};
pub use shortlist::Shortlist;

use crate::quant::{ActQuant, CodebookMatrix, HalfMatrix, PackedTernary, Q8Matrix};
use crate::storage::ByteStorage;
use crate::tensor::Tensor;
use crate::{bail, Result};

/// Named tensors (`model.state_dict()`), ordered by name.
pub type StateDict = BTreeMap<String, Tensor>;

/// How a parameter is stored once a model is packed for inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamKind {
    /// Kept in floating point (norms, embeddings, adapters).
    Dense,
    /// Latent weight that is ternarised in the forward pass and packed on export.
    Ternary,
}

/// A trainable tensor with its (relative) name.
#[derive(Clone)]
pub struct Param {
    pub name: String,
    pub tensor: Tensor,
    pub kind: ParamKind,
}

impl Param {
    pub fn dense(name: &str, tensor: &Tensor) -> Self {
        Self { name: name.to_string(), tensor: tensor.clone(), kind: ParamKind::Dense }
    }

    pub fn ternary(name: &str, tensor: &Tensor) -> Self {
        Self { name: name.to_string(), tensor: tensor.clone(), kind: ParamKind::Ternary }
    }
}

/// Non-trainable state that is persisted with the model.
#[derive(Clone)]
pub enum Buffer {
    /// Frozen packed ternary weights.
    Packed(Arc<PackedTernary>),
    /// Frozen 16-bit dense weights.
    Half(Arc<HalfMatrix>),
    /// Frozen 8-bit dense weights.
    Q8(Arc<Q8Matrix>),
    /// Frozen dense weights in a codebook encoding.
    Codebook(Arc<CodebookMatrix>),
}

impl Buffer {
    pub fn numel(&self) -> usize {
        match self {
            Self::Packed(p) => p.numel(),
            Self::Half(h) => h.numel(),
            Self::Q8(q) => q.numel(),
            Self::Codebook(c) => c.numel(),
        }
    }

    /// `[rows, cols]`.
    pub fn shape(&self) -> [usize; 2] {
        let (rows, cols) = match self {
            Self::Packed(p) => p.shape(),
            Self::Half(h) => h.shape(),
            Self::Q8(q) => q.shape(),
            Self::Codebook(c) => c.shape(),
        };
        [rows, cols]
    }

    /// The weight at row-major `index` as the forward pass computes with
    /// it: a ternary level times its scale, or a 16-bit or 8-bit value
    /// decoded.
    pub fn value(&self, index: usize) -> f32 {
        let [_, cols] = self.shape();
        let (row, col) = (index / cols, index % cols);
        match self {
            Self::Packed(p) => p.value(row, col),
            Self::Half(h) => h.value(row, col),
            Self::Q8(q) => q.value(row, col),
            Self::Codebook(c) => c.value(row, col),
        }
    }

    /// Bytes of storage (packed codes plus block scales, or 16-bit values).
    pub fn bytes(&self) -> usize {
        self.storage().iter().map(|d| d.len()).sum()
    }

    /// Those of [`Buffer::bytes`] that are pages of a mapped file, not memory
    /// of their own.
    pub fn mapped_bytes(&self) -> usize {
        self.storage().iter().filter(|d| d.is_mapped()).map(|d| d.len()).sum()
    }

    /// The stored bytes: packed codes and block scales, 16-bit values, or
    /// 8-bit codes and their scales.
    pub fn data(&self) -> Vec<&[u8]> {
        self.storage().into_iter().map(|d| &d[..]).collect()
    }

    fn storage(&self) -> Vec<&ByteStorage> {
        match self {
            Self::Packed(p) => [Some(p.storage()), p.block_scales()].into_iter().flatten().collect(),
            Self::Half(h) => vec![h.storage()],
            Self::Q8(q) => vec![q.codes(), q.scales()],
            Self::Codebook(c) => vec![c.storage()],
        }
    }
}

/// Leaf names of parameters, shared by modules (`own_params`) and builders
/// (load paths), so the two can never disagree.
pub mod names {
    pub const WEIGHT: &str = "weight";
    pub const BIAS: &str = "bias";
    pub const LORA_A: &str = "lora_a";
    pub const LORA_B: &str = "lora_b";
}

/// Join a parent path and a child name (empty names flatten into the parent).
pub fn join_path(prefix: &str, name: &str) -> String {
    match (prefix.is_empty(), name.is_empty()) {
        (true, _) => name.to_string(),
        (_, true) => prefix.to_string(),
        _ => format!("{prefix}.{name}"),
    }
}

/// Outcome of [`Module::load_state_dict`].
#[derive(Debug, Default, Clone)]
pub struct LoadReport {
    pub loaded: Vec<String>,
    pub missing: Vec<String>,
    pub unexpected: Vec<String>,
}

/// Base trait of all layers and models.
pub trait Module: Send + Sync {
    /// Parameters owned directly by this module.
    fn own_params(&self) -> Vec<Param> {
        Vec::new()
    }

    /// Buffers owned directly by this module.
    fn own_buffers(&self) -> Vec<(String, Buffer)> {
        Vec::new()
    }

    /// Direct sub-modules with their attribute names.
    fn children(&self) -> Vec<(String, &dyn Module)> {
        Vec::new()
    }

    /// Hook for layers whose behaviour depends on train/eval mode.
    fn on_mode_change(&self, _training: bool) {}

    /// Hook for modules that hold adapters ([`LoRA`]): turn their update on
    /// or off. Called by the crate's adapter switch only
    /// ([`Transformer::with_adapters_off`](crate::models::Transformer::with_adapters_off)).
    fn on_adapter_switch(&self, _enabled: bool) {}

    // ── provided ───────────────────────────────────────────────────────

    /// All parameters of the tree with fully-qualified names.
    fn named_params(&self) -> Vec<Param> {
        let mut out = Vec::new();
        self.collect_params("", &mut out);
        out
    }

    #[doc(hidden)]
    fn collect_params(&self, prefix: &str, out: &mut Vec<Param>) {
        for mut p in self.own_params() {
            p.name = join_path(prefix, &p.name);
            out.push(p);
        }
        for (name, child) in self.children() {
            child.collect_params(&join_path(prefix, &name), out);
        }
    }

    /// All buffers of the tree with fully-qualified names.
    fn named_buffers(&self) -> Vec<(String, Buffer)> {
        let mut out = Vec::new();
        self.collect_buffers("", &mut out);
        out
    }

    #[doc(hidden)]
    fn collect_buffers(&self, prefix: &str, out: &mut Vec<(String, Buffer)>) {
        out.extend(self.own_buffers().into_iter().map(|(n, b)| (join_path(prefix, &n), b)));
        for (name, child) in self.children() {
            child.collect_buffers(&join_path(prefix, &name), out);
        }
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.named_params().into_iter().map(|p| (p.name, p.tensor)).collect()
    }

    fn parameter_names(&self) -> Vec<String> {
        self.named_params().into_iter().map(|p| p.name).collect()
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.named_params().into_iter().map(|p| p.tensor).collect()
    }

    /// Parameters that currently require gradients.
    fn trainable_parameters(&self) -> Vec<(String, Tensor)> {
        self.named_parameters().into_iter().filter(|(_, t)| t.requires_grad()).collect()
    }

    /// Number of scalar parameters (including packed weights).
    fn num_parameters(&self) -> usize {
        let dense: usize = self.parameters().iter().map(Tensor::numel).sum();
        dense + self.named_buffers().iter().map(|(_, b)| b.numel()).sum::<usize>()
    }

    fn num_trainable_parameters(&self) -> usize {
        self.trainable_parameters().iter().map(|(_, t)| t.numel()).sum()
    }

    fn zero_grad(&self) {
        self.parameters().iter().for_each(Tensor::zero_grad);
    }

    /// Enable or disable gradients for every parameter.
    fn requires_grad_(&self, requires_grad: bool) {
        self.parameters().iter().for_each(|t| t.set_requires_grad(requires_grad));
    }

    /// Freeze everything except parameters whose name satisfies `keep`.
    fn freeze_except(&self, keep: &dyn Fn(&str) -> bool) {
        for (name, t) in self.named_parameters() {
            t.set_requires_grad(keep(&name));
        }
    }

    fn set_training(&self, training: bool) {
        self.on_mode_change(training);
        for (_, child) in self.children() {
            child.set_training(training);
        }
    }

    fn train(&self) {
        self.set_training(true);
    }

    fn eval(&self) {
        self.set_training(false);
    }

    /// Parameter values keyed by name (sharing storage with the module).
    fn state_dict(&self) -> StateDict {
        self.named_parameters().into_iter().map(|(n, t)| (n, t.detach())).collect()
    }

    /// Copy matching tensors into this module's parameters.
    fn load_state_dict(&self, state: &StateDict, strict: bool) -> Result<LoadReport> {
        let mut report = LoadReport::default();
        let params = self.named_parameters();
        for (name, t) in &params {
            match state.get(name) {
                Some(src) if src.shape() != t.shape() => {
                    bail!(Shape, "'{name}': checkpoint {} vs model {}", src.shape(), t.shape());
                }
                Some(src) => {
                    t.copy_(src)?;
                    report.loaded.push(name.clone());
                }
                None => report.missing.push(name.clone()),
            }
        }
        let known: std::collections::HashSet<&str> = params.iter().map(|(n, _)| n.as_str()).collect();
        report.unexpected = state.keys().filter(|k| !known.contains(k.as_str())).cloned().collect();
        if strict && !(report.missing.is_empty() && report.unexpected.is_empty()) {
            bail!(Format, "state dict mismatch: missing {:?}, unexpected {:?}", report.missing, report.unexpected);
        }
        Ok(report)
    }
}

/// A module with a single tensor input and output.
pub trait Forward: Module {
    fn forward(&self, x: &Tensor) -> Tensor;
}

/// A linear map `[..., in] → [..., out]` (dense, ternary, packed or adapted).
pub trait Projection: Forward {
    fn in_features(&self) -> usize;
    fn out_features(&self) -> usize;

    /// Packed weights when this is exactly an int8-activation packed ternary
    /// map, which lets [`project_all`] fuse it with its siblings.
    fn packed_int8(&self) -> Option<(&Arc<PackedTernary>, ActQuant)> {
        None
    }

    /// The weights when this is exactly a map by a matrix in a codebook
    /// encoding, which mixtures of experts evaluate together.
    fn codebook(&self) -> Option<&Arc<CodebookMatrix>> {
        None
    }

    /// A cheaper way to the `keep` largest outputs, where there is one: for
    /// frozen weights that are not ternary and have many more outputs.
    fn shortlist(&self, _keep: usize) -> Option<Result<Shortlist>> {
        None
    }

    /// The input rotation of a [`RotatedProjection`] and the projection it wraps.
    fn rotation(&self) -> Option<(&Rotation, &dyn Projection)> {
        None
    }

    /// The frozen base and the low-rank update of a [`LoRA`]-adapted map,
    /// which lets [`project_all`] fuse the bases of adapted siblings.
    fn low_rank(&self) -> Option<(&dyn Projection, &LowRank)> {
        None
    }
}

/// Apply projections that share the input `x`. When all of them are packed
/// int8 maps, the activations are quantised once and evaluated in one kernel
/// pass, as are maps in codebook encodings; other projections run on their own. LoRA-adapted maps take
/// part through their frozen bases, their low-rank updates added afterwards.
pub fn project_all<const N: usize>(x: &Tensor, projections: [&dyn Projection; N]) -> [Tensor; N] {
    // Projections expecting the same rotated input share one rotation.
    if let Some((first, _)) = projections[0].rotation() {
        let inner: Option<Vec<&dyn Projection>> =
            projections.iter().map(|p| p.rotation().filter(|(r, _)| r.same_as(first)).map(|(_, inner)| inner)).collect();
        if let Some(inner) = inner {
            let inner: [&dyn Projection; N] = inner.try_into().unwrap_or_else(|_| unreachable!("one projection each"));
            return project_all(&first.rotate(x, false), inner);
        }
    }
    let adapted = projections.map(|p| p.low_rank());
    if adapted.iter().any(Option::is_some) {
        let bases = std::array::from_fn(|i| adapted[i].map_or(projections[i], |(base, _)| base));
        let mut outputs = project_all(x, bases);
        let updates = outputs.iter_mut().zip(adapted).filter_map(|(y, adapted)| adapted.map(|(_, update)| (update, y)));
        LowRank::add_all(x, updates.collect());
        return outputs;
    }
    let packed: Option<Vec<(&Arc<PackedTernary>, ActQuant)>> = projections.iter().map(|p| p.packed_int8()).collect();
    let outputs = match packed {
        Some(weights) if N > 1 && weights.iter().all(|w| w.1 == weights[0].1) => {
            functional::packed_linear_many(x, &weights.iter().map(|w| w.0).collect::<Vec<_>>(), weights[0].1)
        }
        _ => {
            // Maps in codebook encodings run together, the others on their own.
            let weights: Vec<_> = projections.iter().filter_map(|p| p.codebook()).collect();
            let mut together = if weights.len() > 1 { functional::codebook_linear_many(x, &weights) } else { Vec::new() }.into_iter();
            let next = |p: &&dyn Projection| p.codebook().and_then(|_| together.next()).unwrap_or_else(|| p.forward(x));
            projections.iter().map(next).collect()
        }
    };
    outputs.try_into().unwrap_or_else(|_| unreachable!("one output per projection"))
}

impl<T: Module + ?Sized> Module for Box<T> {
    fn own_params(&self) -> Vec<Param> {
        (**self).own_params()
    }

    fn own_buffers(&self) -> Vec<(String, Buffer)> {
        (**self).own_buffers()
    }

    fn children(&self) -> Vec<(String, &dyn Module)> {
        (**self).children()
    }

    fn on_mode_change(&self, training: bool) {
        (**self).on_mode_change(training)
    }

    fn on_adapter_switch(&self, enabled: bool) {
        (**self).on_adapter_switch(enabled)
    }
}

/// Turn every adapter of the tree under `module` on or off: off, it
/// computes exactly what its base does. Not for use while another thread
/// runs a forward pass on it; [`Transformer::with_adapters_off`] is the
/// one caller outside tests, on the whole model.
///
/// [`Transformer::with_adapters_off`]: crate::models::Transformer::with_adapters_off
pub(crate) fn switch_adapters(module: &dyn Module, enabled: bool) {
    module.on_adapter_switch(enabled);
    for (_, child) in module.children() {
        switch_adapters(child, enabled);
    }
}

impl<T: Forward + ?Sized> Forward for Box<T> {
    fn forward(&self, x: &Tensor) -> Tensor {
        (**self).forward(x)
    }
}

//! LoRA adapters stored apart from their base model.
//!
//! An adapter file is a safetensors file with the `lora_a`/`lora_b` tensors
//! of every adapted projection under the model's parameter names. Its
//! metadata names the format, holds the [`LoraConfig`] and the
//! [`Transformer::base_fingerprint`] of the model the adapter was trained
//! on: megabytes where the model takes hundreds, and refused by any other
//! base (a lossless conversion of it is the same base).

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::safetensors::{self, RawTensor, SafeTensors};
use super::{Checkpoint, TensorSource, Unread};
use crate::dtype::DType;
use crate::models::{Transformer, TransformerConfig};
use crate::nn::names::{LORA_A, LORA_B};
use crate::nn::{join_path, Buffer, LoraConfig, Module, ParamKind, RowTable};
use crate::quant::{CodebookMatrix, HalfMatrix, PackedTernary, Q8Matrix, TernaryLayout};
use crate::tensor::Tensor;
use crate::{bail, Result, TritError};

/// Value of the `format` metadata entry of adapter files.
pub const FORMAT: &str = "trit-lora";
const FORMAT_KEY: &str = "format";
/// Version of the format, in the `version` metadata entry. Files of the
/// unreleased version 1 have none: their base fingerprint hashed the bytes
/// the base was stored in, not its values, and compares with no model now.
pub const VERSION: u32 = 2;
const VERSION_KEY: &str = "version";
/// Metadata entry with the JSON [`LoraConfig`].
const CONFIG_KEY: &str = "lora_config";
/// Metadata entry with the base fingerprint (16 hexadecimal digits).
const BASE_KEY: &str = "base_fingerprint";

/// Write the LoRA adapters of `model` to `path`, their values stored as
/// `dtype` (a floating-point type), and return the size of the file.
pub fn save_adapter(path: impl AsRef<Path>, model: &Transformer, dtype: DType) -> Result<u64> {
    let path = path.as_ref();
    let Some(config) = &model.config().lora else { bail!(Config, "the model has no LoRA adapters to save") };
    if dtype.float_size().is_none() {
        bail!(Config, "adapters are stored as floating-point values, not {dtype}");
    }
    let tensors =
        adapter_tensors(model)?.into_iter().map(|(name, t)| RawTensor::from_tensor(name, &t, dtype)).collect::<Result<Vec<_>>>()?;
    if tensors.is_empty() {
        bail!(Config, "the LoRA targets of the model name none of its projections");
    }
    let metadata = BTreeMap::from([
        (FORMAT_KEY.to_string(), FORMAT.to_string()),
        (VERSION_KEY.to_string(), VERSION.to_string()),
        (CONFIG_KEY.to_string(), serde_json::to_string(config)?),
        (BASE_KEY.to_string(), format!("{:016x}", model.base_fingerprint())),
    ]);
    safetensors::save(path, &tensors, &metadata)?;
    Ok(std::fs::metadata(path)?.len())
}

/// The LoRA tensors of `model`, trainable or frozen, by name.
fn adapter_tensors(model: &Transformer) -> Result<Vec<(String, Tensor)>> {
    let frozen =
        model.named_buffers().into_iter().filter(|(name, _)| LoraConfig::is_adapter_param(name)).map(|(name, buffer)| match buffer {
            Buffer::Half(h) => Ok((name, Tensor::from_vec(h.to_f32(), [h.rows(), h.cols()]))),
            _ => bail!(Format, "LoRA tensor '{name}' is not stored as floating-point values"),
        });
    let trainable = model.named_parameters().into_iter().filter(|(name, _)| LoraConfig::is_adapter_param(name)).map(Ok);
    let mut tensors = trainable.chain(frozen).collect::<Result<Vec<_>>>()?;
    tensors.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(tensors)
}

/// Open the adapter file at `path` (see [`Adapter::open`]).
pub fn load_adapter(path: impl AsRef<Path>) -> Result<Adapter> {
    Adapter::open(path)
}

/// An opened (memory-mapped) adapter file.
pub struct Adapter {
    path: PathBuf,
    config: LoraConfig,
    base_fingerprint: u64,
    tensors: SafeTensors,
}

impl Adapter {
    /// Open the adapter file at `path`, checking that it is one: a
    /// safetensors file of LoRA tensors with the metadata [`save_adapter`]
    /// writes, the tensors those its settings describe (see `check_tensors`).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let tensors = SafeTensors::open(path)?;
        let err = |msg: &str| TritError::format_at(path, msg);
        let meta = |key: &str| tensors.metadata().get(key).ok_or_else(|| err(&format!("not a LoRA adapter (no '{key}' metadata)")));
        if meta(FORMAT_KEY)? != FORMAT {
            return Err(err(&format!("not a LoRA adapter (format '{}', expected '{FORMAT}')", meta(FORMAT_KEY)?)));
        }
        match tensors.metadata().get(VERSION_KEY) {
            Some(v) if *v == VERSION.to_string() => {}
            Some(v) => return Err(err(&format!("LoRA adapter of format version {v}; this trit reads version {VERSION}"))),
            None => {
                return Err(err(
                    "LoRA adapter of a development version of trit, whose base fingerprint depended on how the base was stored; \
                     train it again (`trit finetune --adapter-out`)",
                ))
            }
        }
        let config: LoraConfig = serde_json::from_str(meta(CONFIG_KEY)?).map_err(|e| err(&format!("invalid LoRA config: {e}")))?;
        let base_fingerprint = u64::from_str_radix(meta(BASE_KEY)?, 16).map_err(|_| err("invalid base fingerprint"))?;
        if let Some(name) = tensors.names().chain(tensors.raw_names()).find(|name| !LoraConfig::is_adapter_param(name)) {
            return Err(err(&format!("tensor '{name}' is not a LoRA adapter tensor")));
        }
        if tensors.is_empty() && tensors.raw_names().next().is_none() {
            return Err(err("holds no adapter tensors"));
        }
        check_tensors(&tensors, &config).map_err(|e| e.at(path))?;
        Ok(Self { path: path.to_path_buf(), config, base_fingerprint, tensors })
    }

    /// Rank, scale, targets and layers of the adapter.
    pub fn config(&self) -> &LoraConfig {
        &self.config
    }

    /// [`Transformer::base_fingerprint`] of the model the adapter was trained on.
    pub fn base_fingerprint(&self) -> u64 {
        self.base_fingerprint
    }

    /// The file the adapter was read from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Build the model of `config` with this adapter on it: `build` takes
    /// the adapter tensors from the adapter and every other tensor from
    /// `base`. The adapter's settings replace any in `config` (and its
    /// tensors any stored in `base`). Fails unless the result is the model
    /// the adapter was trained on, its adapted projections those the
    /// adapter holds tensors of.
    pub fn build(
        &self,
        base: &dyn TensorSource,
        config: TransformerConfig,
        build: impl FnOnce(&dyn TensorSource, TransformerConfig) -> Result<Transformer>,
    ) -> Result<Transformer> {
        let model = self.adapters().build(base, config, build)?;
        self.check_base(&model)?;
        let names = model.named_buffers().into_iter().map(|(name, _)| name).chain(model.parameter_names());
        let adapted: HashSet<String> = names.filter(|name| LoraConfig::is_adapter_param(name)).collect();
        if let Some(name) = self.tensors.names().find(|name| !adapted.contains(*name)) {
            return Err(self.error(format!("tensor '{name}' belongs to no adapted projection of the model")));
        }
        Ok(model)
    }

    /// Fails unless `model` is the base the adapter was trained on.
    fn check_base(&self, model: &Transformer) -> Result<()> {
        let found = model.base_fingerprint();
        if found != self.base_fingerprint {
            let regrouped = requantised_weight(model).map_or(String::new(), |name| {
                format!(
                    "; the latent weights of this model, such as '{name}', are ternary in groups and computed with \
                     one scale per tensor, unlike those of the model they were converted from, with a scale per group"
                )
            });
            return Err(self.error(format!(
                "was trained on another base model, or on a conversion of this one that changes its weights \
                 (base fingerprint {:016x}, this model {found:016x}{regrouped}): apply it to the model it was trained on \
                 or a lossless conversion of it, or bake it into that model with `trit convert <that model> out.trit --adapter {}`",
                self.base_fingerprint,
                self.path.display()
            )));
        }
        Ok(())
    }

    fn error(&self, msg: String) -> TritError {
        self.adapters().error(msg)
    }

    /// The adapter's tensors and settings, to build a model with.
    fn adapters(&self) -> Adapters<'_> {
        Adapters { tensors: self, config: &self.config, origin: self.describe() }
    }
}

/// The tensors of the adapter file, by parameter name.
impl TensorSource for Adapter {
    fn describe(&self) -> String {
        format!("adapter {}", self.path.display())
    }

    fn dense(&self, name: &str) -> Option<Result<Tensor>> {
        self.tensors.contains(name).then(|| self.tensors.tensor(name))
    }

    fn half(&self, name: &str) -> Option<Result<HalfMatrix>> {
        self.tensors.half(name)
    }
}

/// LoRA adapters to build a model with, in place of any its base stores:
/// the tensors and settings of an adapter file or of a fine-tune
/// checkpoint, which hold every adapter tensor of the model.
pub(super) struct Adapters<'a> {
    tensors: &'a dyn TensorSource,
    config: &'a LoraConfig,
    /// The file, as errors name it.
    origin: String,
}

impl<'a> Adapters<'a> {
    /// The adapters of the fine-tune checkpoint `ckpt`, read from `path`,
    /// checked against its LoRA settings as those of an adapter file are
    /// (see `check_factors`).
    pub(super) fn of_checkpoint(path: &Path, ckpt: &'a Checkpoint) -> Result<Self> {
        let Some(config) = &ckpt.config().lora else {
            bail!(Config, "{} has no LoRA adapters; continue it with `trit train --resume`", path.display())
        };
        let factors = ckpt.model_shapes().filter(|(name, _)| LoraConfig::is_adapter_param(name)).collect();
        check_factors(&factors, config).map_err(|e| e.at(path))?;
        Ok(Self { tensors: ckpt, config, origin: format!("checkpoint {}", path.display()) })
    }

    /// Build the model of `config` with these adapters on it: `build` takes
    /// the adapter tensors from them and every other tensor from `base`.
    /// Their settings replace any in `config` (and their tensors any stored
    /// in `base`); a layer range past the model's layers is refused.
    pub(super) fn build(
        &self,
        base: &dyn TensorSource,
        config: TransformerConfig,
        build: impl FnOnce(&dyn TensorSource, TransformerConfig) -> Result<Transformer>,
    ) -> Result<Transformer> {
        if let Some(range) = self.config.layers.filter(|range| range.start >= config.num_layers) {
            return Err(self.error(format!("adapts layers {range}, beyond the {} layers of this model", config.num_layers)));
        }
        let config = TransformerConfig { lora: Some(self.config.clone()), ..config };
        // Their own errors name them (see `Adapted::dense`).
        build(&Adapted { base, adapters: Some(self) }, config).map_err(|e| match e {
            TritError::Shape(_) => self.error(format!("does not fit the model (trained on another base?): {e}")),
            e => e,
        })
    }

    fn error(&self, msg: String) -> TritError {
        TritError::config(format!("{} {msg}", self.origin))
    }
}

/// Fails unless the tensors of an adapter file are floating-point values,
/// those its settings `config` describe (see `check_factors`).
fn check_tensors(tensors: &SafeTensors, config: &LoraConfig) -> Result<()> {
    if let Some((name, (dtype, ..))) = tensors.raw_names().find_map(|name| Some((name, tensors.raw(name)?))) {
        bail!(Format, "tensor '{name}' holds {dtype} values, not floating-point ones (F32, F16 or BF16)");
    }
    check_factors(&tensors.names().map(|name| (name, tensors.shape(name).unwrap_or_default())).collect(), config)
}

/// Fails unless the settings `config` are valid ([`LoraConfig::validate`])
/// and the adapter tensors of the shapes `factors` (by name) are those they
/// describe, before any model is built on them (a rank, say, sizes what the
/// builder would initialise or check): the two factors of each adapted
/// projection, `lora_a` of shape `[rank, in]` and `lora_b` of shape `[out,
/// rank]`. Their other sizes are the model's, checked when the adapters are
/// built on one ([`Adapters::build`]), as is whether they include every
/// projection that their settings adapt there.
fn check_factors(factors: &BTreeMap<&str, &[usize]>, config: &LoraConfig) -> Result<()> {
    config.validate()?;
    for (&name, dims) in factors {
        let (projection, factor) = name.rsplit_once('.').unwrap_or(("", name));
        if !config.applies_to(projection) {
            bail!(Format, "tensor '{name}' adapts a projection that its LoRA settings ({config}) do not");
        }
        let (partner, rank_axis, layout) = if factor == LORA_A { (LORA_B, 0, "[rank, in]") } else { (LORA_A, 1, "[out, rank]") };
        let partner = join_path(projection, partner);
        if !factors.contains_key(partner.as_str()) {
            bail!(Format, "holds '{name}' but not '{partner}': an adapted projection has both factors");
        }
        if dims.len() != 2 || dims[rank_axis] != config.rank {
            bail!(Format, "tensor '{name}' has shape {dims:?}, not {layout} of the rank {} of its LoRA settings", config.rank);
        }
    }
    Ok(())
}

/// A latent ternary weight of `model` whose values are already ternary in
/// groups, as those of a model ternarised in groups (Bonsai) loaded as
/// latent weights for a checkpoint: the forward pass quantises latent
/// weights again with one absmean scale per tensor (and so does a `.trit`
/// export of them), so such a model computes with other values than the
/// one it was converted from, packed with its group scales as `trit
/// finetune` loads it.
fn requantised_weight(model: &Transformer) -> Option<String> {
    model.named_params().into_iter().find_map(|p| {
        let t = &p.tensor;
        let grouped = p.kind == ParamKind::Ternary
            && PackedTernary::from_ternary_groups(&t.data(), t.size(0), t.size(1), TernaryLayout::COMPUTE).is_ok_and(|g| g.is_some());
        grouped.then_some(p.name)
    })
}

/// The tensors of a base model with other adapters' in place of any it
/// stores, or without adapters none of those.
pub(super) struct Adapted<'a> {
    base: &'a dyn TensorSource,
    adapters: Option<&'a Adapters<'a>>,
}

impl<'a> Adapted<'a> {
    /// The tensors of `base` but its adapters, so that a builder
    /// initialises fresh ones in their place.
    pub(super) fn without_adapters(base: &'a dyn TensorSource) -> Self {
        Self { base, adapters: None }
    }

    /// The base's tensor `name`, unless it is an adapter tensor.
    fn base<T>(&self, name: &str, get: impl FnOnce(&dyn TensorSource) -> Option<T>) -> Option<T> {
        if LoraConfig::is_adapter_param(name) {
            None
        } else {
            get(self.base)
        }
    }
}

impl TensorSource for Adapted<'_> {
    fn describe(&self) -> String {
        match self.adapters {
            Some(adapters) => format!("{} with {}", self.base.describe(), adapters.origin),
            None => format!("{} without its adapters", self.base.describe()),
        }
    }

    /// Fails for an adapter tensor that other adapters lack, so that no
    /// builder initialises one in its place (without adapters, a builder
    /// initialises every one).
    fn dense(&self, name: &str) -> Option<Result<Tensor>> {
        if !LoraConfig::is_adapter_param(name) {
            return self.base.dense(name);
        }
        let adapters = self.adapters?;
        Some(adapters.tensors.dense(name).unwrap_or_else(|| {
            Err(adapters.error(format!("holds no tensor '{name}', which its LoRA settings ({}) adapt in this model", adapters.config)))
        }))
    }

    fn half(&self, name: &str) -> Option<Result<HalfMatrix>> {
        if LoraConfig::is_adapter_param(name) {
            self.adapters?.tensors.half(name)
        } else {
            self.base.half(name)
        }
    }

    fn packed(&self, name: &str) -> Option<Result<PackedTernary>> {
        self.base(name, |b| b.packed(name))
    }

    fn q8(&self, name: &str) -> Option<Result<Q8Matrix>> {
        self.base(name, |b| b.q8(name))
    }

    fn codebook(&self, name: &str) -> Option<Result<CodebookMatrix>> {
        self.base(name, |b| b.codebook(name))
    }

    fn table(&self, name: &str) -> Option<Result<Arc<dyn RowTable>>> {
        self.base.table(name)
    }

    fn unread(&self, requested: &BTreeSet<String>) -> Vec<Unread> {
        self.base.unread(requested)
    }
}

#[cfg(test)]
mod tests;

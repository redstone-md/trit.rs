//! LoRA adapters stored apart from their base model.
//!
//! An adapter file is a safetensors file with the `lora_a`/`lora_b` tensors
//! of every adapted projection under the model's parameter names. Its
//! metadata names the format, holds the [`LoraConfig`] and the
//! [`Transformer::base_fingerprint`] of the model the adapter was trained
//! on: megabytes where the model takes hundreds, and refused by any other
//! base (a lossless conversion of it is the same base).

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use super::safetensors::{self, RawTensor, SafeTensors};
use super::TensorSource;
use crate::dtype::DType;
use crate::models::{Transformer, TransformerConfig};
use crate::nn::{Buffer, LoraConfig, Module, ParamKind};
use crate::quant::{HalfMatrix, PackedTernary, Q8Matrix, TernaryLayout};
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
    /// writes.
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
        if tensors.is_empty() {
            return Err(err("holds no adapter tensors"));
        }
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
        let config = TransformerConfig { lora: Some(self.config.clone()), ..config };
        let source = Adapted { base, adapter: self };
        let model = build(&source, config).map_err(|e| match e {
            TritError::Shape(_) | TritError::MissingTensor(_) | TritError::Config(_) => {
                self.error(format!("does not fit the model (an adapter of another base?): {e}"))
            }
            e => e,
        })?;
        self.check_base(&model)?;
        let names = model.named_buffers().into_iter().map(|(name, _)| name).chain(model.parameter_names());
        let adapted: HashSet<String> = names.filter(|name| LoraConfig::is_adapter_param(name)).collect();
        if let Some(name) = self.tensors.names().find(|name| !adapted.contains(*name)) {
            return Err(self.error(format!("tensor '{name}' belongs to no adapted projection of the model")));
        }
        // A builder that initialises missing adapter tensors must not fill
        // the gaps of an adapter.
        if let Some(name) = adapted.iter().find(|name| !self.tensors.contains(name)) {
            return Err(self.error(format!("holds no tensor '{name}' of the model's adapted projections")));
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
                     one scale per tensor, unlike packed"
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
        TritError::config(format!("adapter {} {msg}", self.path.display()))
    }
}

/// A latent ternary weight of `model` whose values are already ternary in
/// groups, as those of a model ternarised in groups (Bonsai) loaded as
/// latent weights for a checkpoint: the forward pass quantises latent
/// weights again with one absmean scale per tensor, so such a model
/// computes with other values than packed, as `trit finetune` loads it.
fn requantised_weight(model: &Transformer) -> Option<String> {
    model.named_params().into_iter().find_map(|p| {
        let t = &p.tensor;
        let grouped = p.kind == ParamKind::Ternary
            && PackedTernary::from_ternary_groups(&t.data(), t.size(0), t.size(1), TernaryLayout::COMPUTE).is_ok_and(|g| g.is_some());
        grouped.then_some(p.name)
    })
}

/// The tensors of a base model with an adapter's in place of any it stores.
struct Adapted<'a> {
    base: &'a dyn TensorSource,
    adapter: &'a Adapter,
}

impl Adapted<'_> {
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
        format!("{} with adapter {}", self.base.describe(), self.adapter.path.display())
    }

    fn dense(&self, name: &str) -> Option<Result<Tensor>> {
        if LoraConfig::is_adapter_param(name) {
            let tensors = &self.adapter.tensors;
            tensors.contains(name).then(|| tensors.tensor(name))
        } else {
            self.base.dense(name)
        }
    }

    fn half(&self, name: &str) -> Option<Result<HalfMatrix>> {
        if LoraConfig::is_adapter_param(name) {
            self.adapter.tensors.half(name)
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{Checkpoint, SourceBuilder};
    use crate::nn::names::LORA_B;
    use crate::testing::TempDir;

    /// A random model without adapters, saved as `base.safetensors` in `dir`.
    fn base(dir: &TempDir) -> Checkpoint {
        crate::rng::manual_seed(3);
        let path = dir.file("base.safetensors");
        Checkpoint::save(&path, &Transformer::new(TransformerConfig::new(40, 32, 2, 4, 2, 64)).unwrap(), None, 0, None).unwrap();
        Checkpoint::open(&path).unwrap()
    }

    /// The model of `base` with `lora` adapters whose `B` is random.
    fn adapt(base: &Checkpoint, lora: LoraConfig) -> Transformer {
        let cfg = TransformerConfig { lora: Some(lora), ..base.config().clone() };
        let model = Transformer::build(cfg, &mut SourceBuilder::new(base).init_missing_adapters(true)).unwrap();
        for (_, b) in model.named_parameters().into_iter().filter(|(name, _)| name.ends_with(LORA_B)) {
            b.copy_(&Tensor::randn(b.dims().to_vec())).unwrap();
        }
        model
    }

    fn q_and_down() -> LoraConfig {
        LoraConfig { rank: 2, alpha: 4.0, targets: vec!["q_proj".into(), "down_proj".into()], layers: None }
    }

    /// Rewrite the adapter file at `path` with its tensors and metadata changed by `edit`.
    fn rewrite(path: &Path, edit: impl FnOnce(&mut Vec<RawTensor>, &mut BTreeMap<String, String>)) {
        let st = SafeTensors::open(path).unwrap();
        let mut tensors: Vec<RawTensor> =
            st.names().map(|n| RawTensor::from_tensor(n, &st.tensor(n).unwrap(), DType::F32).unwrap()).collect();
        let mut metadata = st.metadata().clone();
        drop(st);
        edit(&mut tensors, &mut metadata);
        safetensors::save(path, &tensors, &metadata).unwrap();
    }

    #[test]
    fn adapters_round_trip_with_their_settings() {
        let dir = TempDir::new("adapter-roundtrip");
        let model = adapt(&base(&dir), q_and_down());
        let path = dir.file("a.safetensors");
        let bytes = save_adapter(&path, &model, DType::F32).unwrap();
        assert_eq!(bytes, std::fs::metadata(&path).unwrap().len());

        let adapter = load_adapter(&path).unwrap();
        assert_eq!(adapter.config(), model.config().lora.as_ref().unwrap());
        assert_eq!(adapter.base_fingerprint(), model.base_fingerprint());
        assert_eq!(adapter.tensors.len(), 2 * 2 * 2, "q_proj and down_proj of two layers");
        for (name, t) in model.named_parameters().into_iter().filter(|(n, _)| LoraConfig::is_adapter_param(n)) {
            assert_eq!(adapter.tensors.tensor(&name).unwrap().to_vec(), t.to_vec(), "{name}");
        }
    }

    #[test]
    fn adapters_replace_those_of_the_base() {
        let dir = TempDir::new("adapter-replace");
        let base = base(&dir);
        let model = adapt(&base, q_and_down());
        let path = dir.file("a.safetensors");
        save_adapter(&path, &model, DType::F32).unwrap();
        // The base now stores adapters of another rank on every projection.
        let tuned = dir.file("tuned.safetensors");
        Checkpoint::save(&tuned, &adapt(&base, LoraConfig { rank: 3, targets: Vec::new(), ..q_and_down() }), None, 0, None).unwrap();
        let tuned = Checkpoint::open(&tuned).unwrap();

        let built = load_adapter(&path)
            .unwrap()
            .build(&tuned, tuned.config().clone(), |source, cfg| Transformer::build(cfg, &mut SourceBuilder::new(source)))
            .unwrap();
        assert_eq!(built.config().lora, model.config().lora);
        assert_eq!(built.parameter_names(), model.parameter_names());
        for ((name, a), (_, b)) in built.named_parameters().iter().zip(model.named_parameters()) {
            assert_eq!(a.to_vec(), b.to_vec(), "{name}");
        }
    }

    #[test]
    fn only_adapter_files_open() {
        let dir = TempDir::new("adapter-reject");
        let base = base(&dir);
        let model = adapt(&base, q_and_down());
        let path = dir.file("x.safetensors");
        assert!(save_adapter(&path, &model, DType::Ternary2).is_err());
        let plain = Transformer::build(base.config().clone(), &mut SourceBuilder::new(&base)).unwrap();
        let err = save_adapter(&path, &plain, DType::F16).unwrap_err().to_string();
        assert!(err.contains("no LoRA adapters"), "{err}");

        // A checkpoint is no adapter, nor is an adapter file with other tensors.
        Checkpoint::save(&path, &model, None, 0, None).unwrap();
        let err = Adapter::open(&path).err().unwrap().to_string();
        assert!(err.contains("not a LoRA adapter"), "{err}");
        save_adapter(&path, &model, DType::F16).unwrap();
        rewrite(&path, |tensors, _| tensors.push(RawTensor::from_tensor("norm.weight", &Tensor::ones([32]), DType::F32).unwrap()));
        let err = Adapter::open(&path).err().unwrap().to_string();
        assert!(err.contains("'norm.weight' is not a LoRA adapter tensor"), "{err}");

        // Files of the first, unreleased format recorded a base fingerprint of
        // the stored bytes, which no model computes any more.
        save_adapter(&path, &model, DType::F16).unwrap();
        rewrite(&path, |_, metadata| drop(metadata.remove(VERSION_KEY)));
        let err = Adapter::open(&path).err().unwrap().to_string();
        assert!(err.contains("development version of trit") && err.contains("train it again"), "{err}");
        rewrite(&path, |_, metadata| drop(metadata.insert(VERSION_KEY.into(), "3".into())));
        let err = Adapter::open(&path).err().unwrap().to_string();
        assert!(err.contains("format version 3; this trit reads version 2"), "{err}");
    }

    #[test]
    fn adapters_short_of_a_tensor_are_refused_even_to_builders_that_fill_gaps() {
        let dir = TempDir::new("adapter-short");
        let base = base(&dir);
        let path = dir.file("a.safetensors");
        save_adapter(&path, &adapt(&base, q_and_down()), DType::F32).unwrap();
        let mut dropped = String::new();
        rewrite(&path, |tensors, _| dropped = tensors.remove(0).name);
        let adapter = load_adapter(&path).unwrap();
        for init in [false, true] {
            let build =
                |source: &dyn TensorSource, cfg| Transformer::build(cfg, &mut SourceBuilder::new(source).init_missing_adapters(init));
            let err = adapter.build(&base, base.config().clone(), build).err().unwrap().to_string();
            assert!(err.contains(&dropped), "{init}: {err}");
        }
    }
}

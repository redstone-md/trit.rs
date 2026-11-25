//! Model persistence: safetensors, training checkpoints, packed `.trit` files
//! and HuggingFace import.
//!
//! All file formats expose their tensors through [`TensorSource`]; a single
//! [`SourceBuilder`] turns any source into a [`Transformer`], so loading logic
//! is written once for every format.

pub mod checkpoint;
pub mod hf;
pub mod safetensors;
pub mod trit_file;

use std::path::Path;

pub use checkpoint::Checkpoint;
pub use hf::HfModel;
pub use trit_file::{export_trit, ExportOptions, ExportSummary, TritFile};

use crate::models::{Transformer, TransformerConfig};
use crate::nn::{BitLinear, Init, Linear, LoraConfig, PackedBitLinear, ParamBuilder, Projection, ProjectionKind, ProjectionSpec};
use crate::quant::PackedTernary;
use crate::tensor::Tensor;
use crate::tokenizer::AnyTokenizer;
use crate::{Result, TritError};

/// Named tensors stored in some file.
pub trait TensorSource {
    /// Human-readable origin used in error messages.
    fn describe(&self) -> String;

    /// A floating-point tensor, if present.
    fn dense(&self, name: &str) -> Option<Result<Tensor>>;

    /// Packed ternary weights, if present in that form.
    fn packed(&self, _name: &str) -> Option<Result<PackedTernary>> {
        None
    }
}

/// How ternary projections stored as dense weights are materialised.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TernaryMode {
    /// Keep latent `f32` weights (quantisation-aware training).
    Latent,
    /// Quantise and pack immediately (inference; one tensor in `f32` at a time).
    Pack,
}

/// [`ParamBuilder`] that takes every tensor from a [`TensorSource`].
pub struct SourceBuilder<'a> {
    source: &'a dyn TensorSource,
    trainable: bool,
    ternary_mode: TernaryMode,
    init_missing_adapters: bool,
}

impl<'a> SourceBuilder<'a> {
    pub fn new(source: &'a dyn TensorSource) -> Self {
        Self { source, trainable: false, ternary_mode: TernaryMode::Latent, init_missing_adapters: false }
    }

    /// Mark loaded tensors as requiring gradients.
    pub fn trainable(mut self, trainable: bool) -> Self {
        self.trainable = trainable;
        self
    }

    pub fn ternary_mode(mut self, mode: TernaryMode) -> Self {
        self.ternary_mode = mode;
        self
    }

    /// Initialise LoRA adapters that the source does not contain.
    pub fn init_missing_adapters(mut self, init: bool) -> Self {
        self.init_missing_adapters = init;
        self
    }

    fn missing(&self, path: &str) -> TritError {
        TritError::MissingTensor(format!("{path} (in {})", self.source.describe()))
    }
}

impl ParamBuilder for SourceBuilder<'_> {
    fn tensor(&mut self, path: &str, shape: &[usize], init: Init) -> Result<Tensor> {
        match self.source.dense(path) {
            Some(t) => {
                let t = t?;
                if t.dims() != shape {
                    return Err(TritError::shape(format!("'{path}': stored {} but model expects {shape:?}", t.shape())));
                }
                t.set_requires_grad(self.trainable);
                Ok(t)
            }
            None if self.init_missing_adapters && LoraConfig::is_adapter_param(path) => Ok(init.tensor(shape).requires_grad_()),
            None => Err(self.missing(path)),
        }
    }

    fn projection(&mut self, path: &str, spec: &ProjectionSpec) -> Result<Box<dyn Projection>> {
        let name = format!("{path}.weight");
        let expect = (spec.out_features, spec.in_features);
        if let Some(packed) = self.source.packed(&name) {
            let packed = packed?;
            if packed.shape() != expect {
                return Err(TritError::shape(format!("'{name}': stored {:?} but model expects {expect:?}", packed.shape())));
            }
            return Ok(Box::new(PackedBitLinear::new(packed, spec.quantize_activations)));
        }
        let weight = self.tensor(&name, &[expect.0, expect.1], spec.init)?;
        Ok(match (spec.kind, self.ternary_mode) {
            (ProjectionKind::Dense, _) => Box::new(Linear::from_parts(weight, None)),
            (ProjectionKind::Ternary, TernaryMode::Latent) => Box::new(BitLinear::from_weight(weight, spec.quantize_activations)),
            (ProjectionKind::Ternary, TernaryMode::Pack) => {
                let packed = PackedTernary::quantize(&weight.data(), expect.0, expect.1)?;
                Box::new(PackedBitLinear::new(packed, spec.quantize_activations))
            }
        })
    }
}

/// On-disk model formats understood by [`load_model`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFormat {
    /// Packed inference file (`.trit`).
    Trit,
    /// Training checkpoint (safetensors with latent weights).
    Checkpoint,
    /// HuggingFace directory (`config.json` + `*.safetensors`).
    HuggingFace,
}

impl ModelFormat {
    /// Detect the format of `path` from its contents.
    pub fn detect(path: &Path) -> Result<Self> {
        if path.is_dir() {
            return if path.join("config.json").exists() {
                Ok(Self::HuggingFace)
            } else {
                Err(TritError::format(format!("{}: directory without config.json", path.display())))
            };
        }
        let mut magic = [0u8; 4];
        std::io::Read::read_exact(&mut std::fs::File::open(path)?, &mut magic)?;
        Ok(if &magic == trit_file::MAGIC { Self::Trit } else { Self::Checkpoint })
    }
}

/// Options for [`load_model`].
#[derive(Debug, Clone, Default)]
pub struct LoadOptions {
    /// Make loaded dense tensors trainable.
    pub trainable: bool,
    /// Attach (or replace) LoRA adapters; missing adapter tensors are initialised.
    pub lora: Option<LoraConfig>,
    /// For HuggingFace sources: keep latent weights instead of packing.
    pub latent: bool,
}

/// A model together with what was stored alongside it.
pub struct LoadedModel {
    pub model: Transformer,
    pub tokenizer: Option<AnyTokenizer>,
    pub format: ModelFormat,
    /// Optimiser step of a checkpoint (0 otherwise).
    pub step: u64,
}

/// Load a model from any supported format.
pub fn load_model(path: impl AsRef<Path>, opts: &LoadOptions) -> Result<LoadedModel> {
    let path = path.as_ref();
    let format = ModelFormat::detect(path)?;
    let with_lora = |mut cfg: TransformerConfig| {
        if opts.lora.is_some() {
            cfg.lora = opts.lora.clone();
        }
        cfg
    };
    let build = |source: &dyn TensorSource, cfg: TransformerConfig, mode: TernaryMode| {
        let mut b = SourceBuilder::new(source).trainable(opts.trainable).ternary_mode(mode).init_missing_adapters(opts.lora.is_some());
        Transformer::build(cfg, &mut b)
    };
    match format {
        ModelFormat::Trit => {
            let file = TritFile::open(path)?;
            let model = build(&file, with_lora(file.config().clone()), TernaryMode::Pack)?;
            Ok(LoadedModel { model, tokenizer: file.tokenizer()?, format, step: 0 })
        }
        ModelFormat::Checkpoint => {
            let ckpt = Checkpoint::open(path)?;
            let model = build(&ckpt, with_lora(ckpt.config().clone()), TernaryMode::Latent)?;
            Ok(LoadedModel { model, tokenizer: ckpt.tokenizer()?, format, step: ckpt.step() })
        }
        ModelFormat::HuggingFace => {
            let hf = HfModel::open(path)?;
            let mode = if opts.latent { TernaryMode::Latent } else { TernaryMode::Pack };
            let model = build(&hf, with_lora(hf.config().clone()), mode)?;
            Ok(LoadedModel { model, tokenizer: None, format, step: 0 })
        }
    }
}

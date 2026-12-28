//! Model persistence: safetensors, training checkpoints, packed `.trit` files
//! and HuggingFace import.
//!
//! All file formats expose their tensors through [`TensorSource`]; a single
//! [`SourceBuilder`] turns any source into a [`Transformer`], so loading logic
//! is written once for every format.

pub mod adapter;
pub mod checkpoint;
pub mod gguf;
pub mod hf;
mod mlx;
pub mod mtp;
pub mod safetensors;
pub mod trit_file;
mod unread;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub use adapter::{load_adapter, save_adapter, Adapter};
use adapter::{Adapted, Adapters};
pub use checkpoint::{Checkpoint, TrainingState};
pub use gguf::GgufModel;
pub use hf::HfModel;
pub use mtp::MtpSidecar;
pub use trit_file::{export_trit, ExportOptions, ExportSummary, TritFile, BLOCK_SCALES_SUFFIX, MIN_VERSION, VERSION};
pub use unread::Unread;

use crate::models::{Transformer, TransformerConfig};
use crate::nn::names::WEIGHT;
use crate::nn::{join_path, Init, LoraConfig, Matrix, ParamBuilder, Projection, ProjectionKind, ProjectionSpec};
use crate::quant::{HalfMatrix, PackedTernary, Q8Matrix, TernaryLayout};
use crate::tensor::Tensor;
use crate::tokenizer::{AnyTokenizer, Tokenizer};
use crate::{bail, Result, TritError};

/// Named tensors stored in some file.
pub trait TensorSource {
    /// Human-readable origin used in error messages.
    fn describe(&self) -> String;

    /// A floating-point tensor, if present.
    fn dense(&self, name: &str) -> Option<Result<Tensor>>;

    /// A 2-D 16-bit tensor usable without conversion, if stored that way.
    fn half(&self, _name: &str) -> Option<Result<HalfMatrix>> {
        None
    }

    /// Packed ternary weights, if present in that form.
    fn packed(&self, _name: &str) -> Option<Result<PackedTernary>> {
        None
    }

    /// A 2-D 8-bit matrix, if stored that way.
    fn q8(&self, _name: &str) -> Option<Result<Q8Matrix>> {
        None
    }

    /// Tensors that hold none of the parameters `requested`, redundant ones
    /// aside. Only formats written by other programs may have any.
    fn unread(&self, _requested: &BTreeSet<String>) -> Vec<Unread> {
        Vec::new()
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
    trainable_adapters: bool,
    init_missing_adapters: bool,
    /// Paths of the projections built so far.
    projections: Vec<String>,
}

impl<'a> SourceBuilder<'a> {
    /// `path` as packed ternary weights: stored packed, or stored as 16-bit
    /// values that are exactly ternary in 128-column groups (lossless).
    fn packed_source(&self, path: &str, shape: [usize; 2]) -> Result<Option<PackedTernary>> {
        if let Some(p) = self.source.packed(path) {
            let p = p?;
            check_shape(path, p.shape(), shape)?;
            return Ok(Some(p));
        }
        if self.ternary_mode != TernaryMode::Pack {
            return Ok(None);
        }
        let Some(h) = self.source.half(path) else { return Ok(None) };
        let h = h?;
        check_shape(path, h.shape(), shape)?;
        PackedTernary::from_ternary_group_rows(shape[0], shape[1], TernaryLayout::COMPUTE, |r, out| h.row_f32(r, out))
    }

    pub fn new(source: &'a dyn TensorSource) -> Self {
        Self {
            source,
            trainable: false,
            ternary_mode: TernaryMode::Latent,
            trainable_adapters: false,
            init_missing_adapters: false,
            projections: Vec::new(),
        }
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

    /// Keep the LoRA adapters of the source as `f32` tensors that can be
    /// trained, not frozen 16-bit storage.
    pub fn trainable_adapters(mut self, trainable: bool) -> Self {
        self.trainable_adapters = trainable;
        self
    }

    /// Initialise the LoRA adapters that the source does not contain, as
    /// tensors to train (and so keep those it does as such tensors too).
    /// Their shapes come from the configuration alone: never for adapters
    /// that a file must hold, whose settings only its tensors bound.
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
                let mut t = t?;
                // Layouts that differ only in unit dimensions (e.g. a depthwise
                // convolution stored as [c, 1, k] or [c, k, 1]) are reshaped.
                let squeeze = |d: &[usize]| d.iter().copied().filter(|&x| x != 1).collect::<Vec<_>>();
                if t.dims() != shape && squeeze(t.dims()) == squeeze(shape) {
                    t = t.reshape(shape.to_vec());
                }
                if t.dims() != shape {
                    bail!(Shape, "'{path}': stored {} but model expects {shape:?}", t.shape());
                }
                t.set_requires_grad(self.trainable);
                Ok(t)
            }
            None if self.init_missing_adapters && LoraConfig::is_adapter_param(path) => Ok(init.tensor(shape).requires_grad_()),
            None => Err(self.missing(path)),
        }
    }

    fn optional(&mut self, path: &str, shape: &[usize]) -> Result<Option<Tensor>> {
        match self.source.dense(path) {
            Some(t) => {
                let t = t?;
                if t.dims() != shape {
                    bail!(Shape, "'{path}': stored {} but model expects {shape:?}", t.shape());
                }
                Ok(Some(t))
            }
            None => Ok(None),
        }
    }

    fn matrix(&mut self, path: &str, shape: [usize; 2], init: Init) -> Result<Matrix> {
        // Frozen packed and 16-bit tensors stay in their storage (no f32 copy);
        // 16-bit tables that are exactly ternary in groups are packed.
        if self.trainable && self.source.packed(path).is_some() {
            bail!(Config, "'{path}' is stored packed and cannot be made trainable");
        }
        if !self.trainable {
            if let Some(p) = self.packed_source(path, shape)? {
                return Ok(Matrix::Packed(Arc::new(p.into_layout(TernaryLayout::COMPUTE))));
            }
            if let Some(q) = self.source.q8(path) {
                let q = q?;
                check_shape(path, q.shape(), shape)?;
                return Ok(Matrix::Q8(Arc::new(q)));
            }
            if let Some(h) = self.source.half(path) {
                let h = h?;
                check_shape(path, h.shape(), shape)?;
                return Ok(Matrix::Half(Arc::new(h)));
            }
        }
        Ok(Matrix::Tensor(self.tensor(path, &shape, init)?))
    }

    fn adapter(&mut self, path: &str, shape: [usize; 2], init: Init) -> Result<Matrix> {
        if !self.trainable && !self.trainable_adapters && !self.init_missing_adapters {
            if let Some(h) = self.source.half(path) {
                let h = h?;
                check_shape(path, h.shape(), shape)?;
                return Ok(Matrix::Half(Arc::new(h)));
            }
        }
        Ok(Matrix::Tensor(self.tensor(path, &shape, init)?))
    }

    fn projection(&mut self, path: &str, spec: &ProjectionSpec) -> Result<Box<dyn Projection>> {
        self.projections.push(path.to_string());
        let name = join_path(path, WEIGHT);
        let [rows, cols] = spec.weight_shape();
        if let Some(packed) = self.source.packed(&name) {
            let packed = packed.map_err(|e| e.at(name.as_ref()))?;
            check_shape(&name, packed.shape(), [rows, cols])?;
            return Ok(spec.packed(packed));
        }
        if spec.kind == ProjectionKind::Dense {
            return Ok(spec.dense(self.matrix(&name, [rows, cols], spec.init)?));
        }
        if !self.trainable && self.ternary_mode == TernaryMode::Pack {
            if let Some(p) = self.packed_source(&name, [rows, cols])? {
                return Ok(spec.packed(p));
            }
        }
        let weight = self.tensor(&name, &[rows, cols], spec.init)?;
        Ok(match self.ternary_mode {
            TernaryMode::Pack => spec.packed(PackedTernary::from_weight(&weight, TernaryLayout::COMPUTE).map_err(|e| e.at(name.as_ref()))?),
            TernaryMode::Latent => spec.latent(weight),
        })
    }
}

fn check_shape(path: &str, stored: (usize, usize), expected: [usize; 2]) -> Result<()> {
    if stored != (expected[0], expected[1]) {
        bail!(Shape, "'{path}': stored {stored:?} but model expects {expected:?}");
    }
    Ok(())
}

/// A tensor as stored in a model file, for listings (`trit info --tensors`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorEntry {
    pub name: String,
    /// Storage type, named as in the file (`BF16`, `q4_k`, ...).
    pub dtype: String,
    /// Dimensions, outermost first.
    pub shape: Vec<usize>,
    /// Bytes in the file (`None` for an encoding the crate does not know).
    pub nbytes: Option<u64>,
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
    /// llama.cpp GGUF file.
    Gguf,
}

impl ModelFormat {
    /// The format of the model at `path`, judged from its contents, or `None`
    /// for anything else (a tokenizer JSON, a text file, ...).
    pub fn sniff(path: &Path) -> Result<Option<Self>> {
        if path.is_dir() {
            return Ok(path.join(hf::CONFIG_FILE).exists().then_some(Self::HuggingFace));
        }
        let at = |e| TritError::io_at(path, e);
        let file = std::fs::File::open(path).map_err(at)?;
        let size = file.metadata().map_err(at)?.len();
        // A magic number, or the start of a safetensors file: the `u64`
        // length of its JSON header, then the `{` opening it.
        let mut head = Vec::with_capacity(9);
        std::io::Read::read_to_end(&mut std::io::Read::take(file, 9), &mut head).map_err(at)?;
        let safetensors = head.len() == 9 && head[8] == b'{' && u64::from_le_bytes(head[..8].try_into().expect("8 bytes")) <= size - 8;
        Ok(if head.starts_with(trit_file::MAGIC) {
            Some(Self::Trit)
        } else if head.starts_with(&gguf::MAGIC) {
            Some(Self::Gguf)
        } else {
            safetensors.then_some(Self::Checkpoint)
        })
    }

    /// Detect the format of `path` from its contents.
    pub fn detect(path: &Path) -> Result<Self> {
        Self::sniff(path)?.ok_or_else(|| match path.is_dir() {
            true => TritError::format_at(path, format!("directory without {}", hf::CONFIG_FILE)),
            false => TritError::format_at(path, "not a model (expected a .trit, GGUF or safetensors file)"),
        })
    }
}

/// A tokenizer file (`tokenizer.json` or the crate's own JSON format), or the
/// tokenizer embedded in a model (`.trit`, GGUF, checkpoint or HuggingFace
/// directory).
pub fn load_tokenizer(path: impl AsRef<Path>) -> Result<AnyTokenizer> {
    let path = path.as_ref();
    let named = |t: Result<Option<AnyTokenizer>>| t.map_err(|e| e.at(path));
    let embedded = match ModelFormat::sniff(path)? {
        None => return AnyTokenizer::load(path),
        Some(ModelFormat::Trit) => named(TritFile::open(path)?.tokenizer())?,
        Some(ModelFormat::Checkpoint) => named(Checkpoint::open(path)?.tokenizer())?,
        Some(ModelFormat::Gguf) => named(GgufModel::open(path)?.tokenizer())?,
        // Its errors name the directory's tokenizer.json.
        Some(ModelFormat::HuggingFace) => HfModel::open(path)?.tokenizer()?,
    };
    embedded.ok_or_else(|| TritError::config(format!("{} embeds no tokenizer", path.display())))
}

/// Options for [`load_model`].
#[derive(Debug, Clone, Default)]
pub struct LoadOptions {
    /// Make loaded dense tensors trainable.
    pub trainable: bool,
    /// Attach LoRA adapters; missing adapter tensors are initialised. Every
    /// target must name a projection of the model, and a model that already
    /// has adapters only takes the same configuration (its trained adapters
    /// are loaded), since any other would drop them (as only an `adapter`,
    /// a checkpoint to `resume` or `fresh_adapters` do).
    pub lora: Option<LoraConfig>,
    /// Initialise every adapter of `lora`, in place of any the model
    /// stores, whatever their settings (as an `adapter` file replaces
    /// them): to train new adapters on the model. Needs `lora`.
    pub fresh_adapters: bool,
    /// Apply the adapter file at this path (see [`adapter`]), which must
    /// have been trained on the model; it replaces any adapters stored in
    /// the model and cannot be combined with `lora`.
    pub adapter: Option<PathBuf>,
    /// Load the tensors of `adapter` as `f32` tensors that can be trained
    /// further, instead of frozen 16-bit storage.
    pub train_adapter: bool,
    /// Resume the fine-tune whose checkpoint is at this path: attach its
    /// LoRA adapters, with its settings, in place of any the model stores
    /// (an `adapter` may have replaced those when the run started), as
    /// `f32` tensors that can be trained further. The checkpoint must hold
    /// every adapter tensor of the model: none is initialised, so its
    /// settings size nothing that its tensors do not. Cannot be combined
    /// with `lora` or `adapter`.
    pub resume: Option<PathBuf>,
    /// For HuggingFace sources: keep latent weights instead of packing.
    pub latent: bool,
    /// Leave out the vision tower of a vision-language model (it is never
    /// loaded for training, nor is a multi-token prediction head).
    pub no_vision: bool,
}

/// A model together with what was stored alongside it.
pub struct LoadedModel {
    pub model: Transformer,
    pub tokenizer: Option<AnyTokenizer>,
    pub format: ModelFormat,
    /// Optimiser step of a checkpoint (0 otherwise).
    pub step: u64,
    /// The metadata of a `.trit` file, such as its `source` (empty otherwise).
    pub metadata: BTreeMap<String, String>,
}

/// Load a model from any supported format.
pub fn load_model(path: impl AsRef<Path>, opts: &LoadOptions) -> Result<LoadedModel> {
    let path = path.as_ref();
    let format = ModelFormat::detect(path)?;
    if opts.lora.is_some() && opts.adapter.is_some() {
        bail!(Config, "an adapter brings its own LoRA settings: load with a LoRA config or an adapter, not both");
    }
    if opts.resume.is_some() && (opts.lora.is_some() || opts.adapter.is_some()) {
        bail!(Config, "a fine-tune checkpoint brings its own adapters: resume it without a LoRA config or an adapter");
    }
    if opts.train_adapter && opts.adapter.is_none() {
        bail!(Config, "no adapter to train: train_adapter needs an adapter file");
    }
    if opts.fresh_adapters && opts.lora.is_none() {
        bail!(Config, "no adapters to initialise: fresh_adapters needs a LoRA config");
    }
    let adapter = opts.adapter.as_ref().map(Adapter::open).transpose()?;
    let resumed = opts.resume.as_ref().map(|path| Checkpoint::open(path).map(|ckpt| (path, ckpt))).transpose()?;
    let resumed = resumed.as_ref().map(|(path, ckpt)| Adapters::of_checkpoint(path, ckpt)).transpose()?;
    let with_lora = |mut cfg: TransformerConfig| -> Result<TransformerConfig> {
        if let Some(lora) = &opts.lora {
            lora.validate()?;
            // Opening the file checked the stored settings: flags can give the same.
            if let Some(stored) = cfg.lora.as_ref().filter(|s| !opts.fresh_adapters && !s.same_adapters(lora)) {
                bail!(
                    Config,
                    "the model already has trained LoRA adapters ({stored}) that adapters with {lora} would drop; \
                     use the same rank, alpha, targets and layer range to keep training them"
                );
            }
            cfg.lora = Some(lora.clone());
        }
        if opts.no_vision || opts.trainable {
            cfg.vision = None;
        }
        if opts.trainable {
            cfg.mtp_layers = 0;
        }
        Ok(cfg)
    };
    let build = |source: &dyn TensorSource, cfg: TransformerConfig, mode: TernaryMode| -> Result<Transformer> {
        let build = |source: &dyn TensorSource, cfg: TransformerConfig| -> Result<Transformer> {
            // Adapters to train are tensors; an adapter file or a
            // checkpoint to resume holds all of them (see `Adapters`), so
            // only `lora` initialises any.
            let source = &unread::Recorded::new(source);
            let mut b = SourceBuilder::new(source)
                .trainable(opts.trainable)
                .ternary_mode(mode)
                .trainable_adapters(opts.lora.is_some() || opts.train_adapter || resumed.is_some())
                .init_missing_adapters(opts.lora.is_some());
            let model = Transformer::build(cfg, &mut b)?;
            source.check()?;
            if let Some(lora) = model.config().lora.as_ref().filter(|_| opts.lora.is_some() || resumed.is_some()) {
                // Resumed settings are the checkpoint's.
                lora.check_targets(&b.projections).map_err(|e| match &opts.resume {
                    Some(path) => e.at(path),
                    None => e,
                })?;
            }
            Ok(model)
        };
        let cfg = with_lora(cfg)?;
        match (&adapter, &resumed) {
            (Some(adapter), _) => adapter.build(source, cfg, build),
            (None, Some(resumed)) => resumed.build(source, cfg, build),
            (None, None) if opts.fresh_adapters => build(&Adapted::without_adapters(source), cfg),
            (None, None) => build(source, cfg),
        }
    };
    match format {
        ModelFormat::Trit => {
            let file = TritFile::open(path)?;
            let model = build(&file, file.config().clone(), TernaryMode::Pack)?;
            Ok(LoadedModel { model, tokenizer: file.tokenizer()?, format, step: 0, metadata: file.metadata().clone() })
        }
        ModelFormat::Checkpoint => {
            let ckpt = Checkpoint::open(path)?;
            ckpt.check_complete()?;
            let model = build(&ckpt, ckpt.config().clone(), TernaryMode::Latent)?;
            Ok(LoadedModel { model, tokenizer: ckpt.tokenizer()?, format, step: ckpt.step(), metadata: BTreeMap::new() })
        }

        ModelFormat::Gguf => {
            let gguf = GgufModel::open(path)?;
            let mode = if opts.latent { TernaryMode::Latent } else { TernaryMode::Pack };
            let model = build(&gguf, gguf.config().clone(), mode)?;
            // Like the HuggingFace path, an unsupported embedded tokenizer must
            // not prevent loading the weights.
            let tokenizer = gguf.tokenizer().unwrap_or_else(|e| {
                eprintln!("warning: ignoring embedded GGUF tokenizer: {e}");
                None
            });
            Ok(LoadedModel { model, tokenizer, format, step: 0, metadata: BTreeMap::new() })
        }
        ModelFormat::HuggingFace => {
            let hf = HfModel::open(path)?;
            let mode = if opts.latent { TernaryMode::Latent } else { TernaryMode::Pack };
            let model = build(&hf, hf.config().clone(), mode)?;
            // The directory's tokenizer is optional: an unsupported kind must not
            // prevent loading the weights (a tokenizer can be given separately).
            let tokenizer = hf.tokenizer().unwrap_or_else(|e| {
                eprintln!("warning: ignoring {}: {e}", hf::TOKENIZER_FILE);
                None
            });
            Ok(LoadedModel { model, tokenizer, format, step: 0, metadata: BTreeMap::new() })
        }
    }
}

/// [`load_model`] with the tokenizer at `tokenizer` (a tokenizer file or a
/// model) in place of the one stored with it, if given; fails when the
/// tokenizer has more tokens than the model's vocabulary.
pub fn load_with_tokenizer(model: &Path, tokenizer: Option<&Path>, opts: &LoadOptions) -> Result<(LoadedModel, Option<AnyTokenizer>)> {
    // The override first: a wrong path fails before the slow model load.
    let tokenizer = tokenizer.map(load_tokenizer).transpose()?;
    let loaded = load_model(model, opts)?;
    let tokenizer = tokenizer.or_else(|| loaded.tokenizer.clone());
    let vocab = loaded.model.config().vocab_size;
    if let Some(t) = tokenizer.as_ref().filter(|t| t.vocab_size() > vocab) {
        bail!(Config, "tokenizer has {} tokens but the model vocabulary is {vocab}", t.vocab_size());
    }
    Ok((loaded, tokenizer))
}

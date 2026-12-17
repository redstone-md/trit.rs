//! Training checkpoints: latent weights, optimiser state, config, tokenizer
//! and the position of the training data in a single safetensors file.

use std::collections::BTreeMap;
use std::path::Path;

use super::safetensors::{self, RawTensor, SafeTensors};
use super::TensorSource;
use crate::data::DataPosition;
use crate::dtype::DType;
use crate::models::{Transformer, TransformerConfig};
use crate::nn::{LoraConfig, Module, StateDict};
use crate::optim::Optimizer;
use crate::tensor::Tensor;
use crate::tokenizer::AnyTokenizer;
use crate::{bail, Result, TritError};

const FORMAT: &str = "trit-checkpoint";
const MODEL_PREFIX: &str = "model.";
const OPTIM_PREFIX: &str = "optim.";
const DATA_KEY: &str = "data";
/// Metadata marking a checkpoint that holds only the trainable parameters.
const CONTENTS_KEY: &str = "contents";
const TRAINABLE_ONLY: &str = "trainable";
/// Metadata of a partial checkpoint: [`Transformer::fingerprint`] of the
/// fine-tuned model it was saved from, which identifies the base model.
const FINGERPRINT_KEY: &str = "model_fingerprint";

/// An opened checkpoint file.
pub struct Checkpoint {
    file: SafeTensors,
    config: TransformerConfig,
    step: u64,
}

impl Checkpoint {
    /// Save model parameters (and optionally optimiser state) to `path`; see
    /// [`Self::save_training`].
    pub fn save(
        path: impl AsRef<Path>,
        model: &Transformer,
        optimizer: Option<&dyn Optimizer>,
        step: u64,
        tokenizer: Option<&AnyTokenizer>,
    ) -> Result<()> {
        Self::save_training(path, model, optimizer, step, None, tokenizer)
    }

    /// Save a model with what its training run needs to continue: optimiser
    /// state, step and the position of the training data.
    ///
    /// Of a LoRA fine-tune of a model with packed (frozen) weights, only the
    /// trained adapters are kept: such a checkpoint is
    /// [partial](Self::is_partial) and continues on top of its base model.
    /// Any other model with packed weights is refused (see `export_trit`).
    pub fn save_training(
        path: impl AsRef<Path>,
        model: &Transformer,
        optimizer: Option<&dyn Optimizer>,
        step: u64,
        data: Option<&DataPosition>,
        tokenizer: Option<&AnyTokenizer>,
    ) -> Result<()> {
        let partial = !model.named_buffers().is_empty();
        let params = if partial { adapters_only(model)? } else { model.named_parameters() };
        let mut tensors = Vec::new();
        for (name, t) in params {
            tensors.push(RawTensor::from_tensor(format!("{MODEL_PREFIX}{name}"), &t, DType::F32)?);
        }
        if let Some(opt) = optimizer {
            for (name, t) in opt.state_dict() {
                tensors.push(RawTensor::from_tensor(format!("{OPTIM_PREFIX}{name}"), &t, DType::F32)?);
            }
        }
        let mut meta = BTreeMap::from([
            ("format".to_string(), FORMAT.to_string()),
            ("config".to_string(), serde_json::to_string(model.config())?),
            ("step".to_string(), step.to_string()),
        ]);
        if let Some(tok) = tokenizer {
            meta.insert("tokenizer".into(), tok.to_json()?);
        }
        if let Some(data) = data {
            meta.insert(DATA_KEY.into(), serde_json::to_string(data)?);
        }
        if partial {
            meta.insert(CONTENTS_KEY.into(), TRAINABLE_ONLY.into());
            meta.insert(FINGERPRINT_KEY.into(), fingerprint(model));
        }
        safetensors::save(path, &tensors, &meta)
    }

    /// Open the checkpoint at `path`, checking that its configuration is
    /// valid ([`TransformerConfig::validate`]); errors name the file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = SafeTensors::open(path)?;
        let meta = file.metadata();
        if meta.get("format").map(String::as_str) != Some(FORMAT) {
            return Err(TritError::format_at(path, "not a trit checkpoint"));
        }
        let config = stored_config(meta).map_err(|e| e.at(path))?;
        let step = meta.get("step").and_then(|s| s.parse().ok()).unwrap_or(0);
        Ok(Self { file, config, step })
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }

    pub fn step(&self) -> u64 {
        self.step
    }

    /// Whether only the trainable parameters of a model with a frozen packed
    /// base (LoRA adapters) were saved, not a whole model.
    pub fn is_partial(&self) -> bool {
        self.file.metadata().get(CONTENTS_KEY).is_some_and(|c| c == TRAINABLE_ONLY)
    }

    /// Fails for a [partial](Self::is_partial) checkpoint, which needs its base model.
    pub fn check_complete(&self) -> Result<()> {
        if self.is_partial() {
            bail!(
                Config,
                "the checkpoint holds only the LoRA adapters of a fine-tune, not a whole model; \
                 continue it on its base model (`trit finetune -m <base> --resume <checkpoint>`)"
            );
        }
        Ok(())
    }

    /// Whether `model`, a base model with the adapters of this
    /// [partial](Self::is_partial) checkpoint loaded, is the fine-tuned model
    /// the checkpoint was saved from: `false` for another base model (its
    /// weights or configuration differ). `None` if the checkpoint does not
    /// record it.
    pub fn saved_from(&self, model: &Transformer) -> Option<bool> {
        let saved = self.file.metadata().get(FINGERPRINT_KEY)?;
        Some(*saved == fingerprint(model))
    }

    /// What the checkpoint stores about its training run, read into memory.
    pub fn training_state(&self) -> Result<TrainingState> {
        let data = self.file.metadata().get(DATA_KEY).map(|j| serde_json::from_str(j)).transpose()?;
        Ok(TrainingState { step: self.step, optimizer: self.optimizer_state()?, data })
    }

    pub fn tokenizer(&self) -> Result<Option<AnyTokenizer>> {
        self.file.metadata().get("tokenizer").map(|j| AnyTokenizer::from_json(j)).transpose()
    }

    fn prefixed(&self, prefix: &str) -> Result<StateDict> {
        self.file
            .names()
            .filter_map(|n| n.strip_prefix(prefix).map(|short| (short.to_string(), n.to_string())))
            .map(|(short, full)| Ok((short, self.file.tensor(&full)?)))
            .collect()
    }

    /// Model parameters keyed by parameter name.
    pub fn model_state(&self) -> Result<StateDict> {
        self.prefixed(MODEL_PREFIX)
    }

    /// Parameter names and shapes of the model tensors, without reading them.
    pub fn model_shapes(&self) -> impl Iterator<Item = (&str, &[usize])> {
        self.file.names().filter_map(|n| Some((n.strip_prefix(MODEL_PREFIX)?, self.file.shape(n)?)))
    }

    /// Optimiser state, if it was saved.
    pub fn optimizer_state(&self) -> Result<Option<StateDict>> {
        let sd = self.prefixed(OPTIM_PREFIX)?;
        Ok((!sd.is_empty()).then_some(sd))
    }
}

/// The configuration in the checkpoint metadata `meta`, which must be valid.
fn stored_config(meta: &BTreeMap<String, String>) -> Result<TransformerConfig> {
    let config: TransformerConfig = serde_json::from_str(meta.get("config").ok_or_else(|| TritError::format("checkpoint has no config"))?)?;
    config.validate()?;
    Ok(config)
}

/// The parameters of a model with packed weights that a checkpoint keeps:
/// its LoRA adapters, which must be all it trains.
fn adapters_only(model: &Transformer) -> Result<Vec<(String, Tensor)>> {
    let trainable = model.trainable_parameters();
    let adapters = !trainable.is_empty() && trainable.iter().all(|(n, _)| LoraConfig::is_adapter_param(n));
    if model.config().lora.is_none() || !adapters {
        bail!(
            Config,
            "model has packed weights; save it with `export_trit` instead \
             (a checkpoint of a packed model holds only the LoRA adapters it trains)"
        );
    }
    Ok(trainable)
}

/// The fingerprint of `model` as stored in checkpoint metadata.
fn fingerprint(model: &Transformer) -> String {
    format!("{:016x}", model.fingerprint())
}

/// The training progress stored in a checkpoint, to continue its run.
#[derive(Clone)]
pub struct TrainingState {
    pub step: u64,
    /// Optimiser state (`None` if the checkpoint was saved without it).
    pub optimizer: Option<StateDict>,
    /// Position of the training data (`None` if the checkpoint was saved
    /// without one, e.g. by an older version).
    pub data: Option<DataPosition>,
}

impl TrainingState {
    /// Prepare `optimizer` to continue the run: the saved optimiser state, or,
    /// if there is none, the saved step with fresh moments. Returns whether
    /// the state was restored.
    pub fn restore_optimizer(&self, optimizer: &mut dyn Optimizer) -> Result<bool> {
        match &self.optimizer {
            Some(state) => optimizer.load_state_dict(state).map(|()| true),
            None => {
                optimizer.set_steps(self.step);
                Ok(false)
            }
        }
    }
}

impl TensorSource for Checkpoint {
    fn describe(&self) -> String {
        "checkpoint".into()
    }

    fn dense(&self, name: &str) -> Option<Result<Tensor>> {
        let full = format!("{MODEL_PREFIX}{name}");
        self.file.contains(&full).then(|| self.file.tensor(&full))
    }
}

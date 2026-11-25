//! Training checkpoints: latent weights, optimiser state, config and tokenizer
//! in a single safetensors file.

use std::collections::BTreeMap;
use std::path::Path;

use super::safetensors::{self, RawTensor, SafeTensors};
use super::TensorSource;
use crate::dtype::DType;
use crate::models::{Transformer, TransformerConfig};
use crate::nn::{Module, StateDict};
use crate::optim::Optimizer;
use crate::tensor::Tensor;
use crate::tokenizer::AnyTokenizer;
use crate::{Result, TritError};

const FORMAT: &str = "trit-checkpoint";
const MODEL_PREFIX: &str = "model.";
const OPTIM_PREFIX: &str = "optim.";

/// An opened checkpoint file.
pub struct Checkpoint {
    file: SafeTensors,
    config: TransformerConfig,
    step: u64,
}

impl Checkpoint {
    /// Save model parameters (and optionally optimiser state) to `path`.
    pub fn save(
        path: impl AsRef<Path>,
        model: &Transformer,
        optimizer: Option<&dyn Optimizer>,
        step: u64,
        tokenizer: Option<&AnyTokenizer>,
    ) -> Result<()> {
        if !model.named_buffers().is_empty() {
            return Err(TritError::config("model has packed weights; save it with `export_trit` instead"));
        }
        let mut tensors = Vec::new();
        for (name, t) in model.named_parameters() {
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
        let path = path.as_ref();
        let tmp = path.with_extension("tmp");
        safetensors::save(&tmp, &tensors, &meta)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = SafeTensors::open(path)?;
        let meta = file.metadata();
        if meta.get("format").map(String::as_str) != Some(FORMAT) {
            return Err(TritError::format(format!("{} is not a trit checkpoint", path.display())));
        }
        let config = serde_json::from_str(meta.get("config").ok_or_else(|| TritError::format("checkpoint has no config"))?)?;
        let step = meta.get("step").and_then(|s| s.parse().ok()).unwrap_or(0);
        Ok(Self { file, config, step })
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }

    pub fn step(&self) -> u64 {
        self.step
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

    /// Optimiser state, if it was saved.
    pub fn optimizer_state(&self) -> Result<Option<StateDict>> {
        let sd = self.prefixed(OPTIM_PREFIX)?;
        Ok((!sd.is_empty()).then_some(sd))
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

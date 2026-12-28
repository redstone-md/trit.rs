//! Where a training run saves its progress.

use std::path::Path;

use trit::data::DataPosition;
use trit::io::{export_trit, save_adapter, Checkpoint, ExportOptions};
use trit::memory::format_bytes;
use trit::models::Transformer;
use trit::nn::Module;
use trit::optim::Optimizer;
use trit::storage::check_writable;
use trit::tokenizer::AnyTokenizer;
use trit::Result;

/// What a training run saves, and where.
#[derive(Clone, Copy)]
pub(super) enum Saves<'a> {
    /// The model to a directory: a checkpoint at every save (of a packed
    /// base, its trained adapters only; see `Checkpoint::save_training`)
    /// and a packed `model.trit` at the end.
    Model(&'a Path),
    /// The LoRA adapters alone to a file, at every save.
    Adapter(&'a Path),
}

impl Saves<'_> {
    /// Create the directory the saves go to and check that the adapter
    /// file can be written there: before training, not after it.
    pub(super) fn prepare(self) -> Result<()> {
        let dir = match self {
            Self::Model(dir) => Some(dir),
            Self::Adapter(file) => file.parent(),
        };
        if let Some(dir) = dir.filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        match self {
            Self::Adapter(file) => check_writable(file),
            Self::Model(_) => Ok(()),
        }
    }

    /// Persist `model` after `step` (`last`: the end of training), with the
    /// position `data` of the training data.
    pub(super) fn save(
        self,
        model: &Transformer,
        tokenizer: Option<&AnyTokenizer>,
        optimizer: &dyn Optimizer,
        step: u64,
        data: &DataPosition,
        last: bool,
    ) -> Result<()> {
        match self {
            Self::Adapter(path) => {
                let bytes = save_adapter(path, model, ExportOptions::DEFAULT_DENSE_DTYPE)?;
                println!("saved adapter {} ({}, step {step})", path.display(), format_bytes(bytes));
            }
            Self::Model(dir) => {
                let path = dir.join("checkpoint.safetensors");
                Checkpoint::save_training(&path, model, Some(optimizer), step, Some(data), tokenizer)?;
                let contents = if model.named_buffers().is_empty() { "" } else { ", LoRA adapters only" };
                println!("saved checkpoint {} (step {step}{contents})", path.display());
                if last {
                    let path = dir.join("model.trit");
                    let s = export_trit(&path, model, tokenizer, &ExportOptions::default())?;
                    println!(
                        "exported {} ({}, {} ternary / {} dense tensors)",
                        path.display(),
                        format_bytes(s.file_bytes),
                        s.ternary_tensors,
                        s.dense_tensors
                    );
                }
            }
        }
        Ok(())
    }
}

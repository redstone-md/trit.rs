//! Continuing `trit train` runs from their checkpoints.

use std::path::{Path, PathBuf};

use trit::data::{DataLoader, TokenDataset};
use trit::io::{Checkpoint, SourceBuilder, TrainingState};
use trit::models::Transformer;
use trit::nn::{LoraConfig, Module};
use trit::optim::Optimizer;
use trit::Result;

/// The training progress of a checkpoint, detached from its file (which a
/// resumed run may overwrite).
pub struct Resume {
    path: PathBuf,
    state: TrainingState,
}

impl Resume {
    pub fn new(path: &Path, ckpt: &Checkpoint) -> Result<Self> {
        Ok(Self { path: path.to_path_buf(), state: ckpt.training_state()? })
    }

    /// Restore the optimiser and the position in the training data.
    pub fn restore(&self, optimizer: &mut dyn Optimizer, train: &mut DataLoader<TokenDataset>) -> Result<()> {
        let restored = self.state.restore_optimizer(optimizer)?;
        let fresh = if restored { "" } else { " (no optimizer state saved: fresh moments)" };
        println!("resuming {} at step {}{fresh}", self.path.display(), optimizer.steps());
        match &self.state.data {
            Some(pos) => match train.seek(pos) {
                Ok(()) => {
                    println!("data: continuing at epoch {}, sequence {} of {}", pos.epoch + 1, pos.cursor, pos.samples);
                    if pos.batch_size != train.batch_size() {
                        println!("note: batch size {} (the checkpoint was trained with {})", train.batch_size(), pos.batch_size);
                    }
                }
                Err(e) => {
                    eprintln!("warning: {e} (other --data, --seq-len, --val-fraction or --seed?); the data restarts from its beginning")
                }
            },
            None if optimizer.steps() > 0 => {
                eprintln!("warning: the checkpoint has no data position; the data restarts from its beginning")
            }
            None => {}
        }
        Ok(())
    }
}

/// The model of a `trit train` checkpoint, ready to train: a LoRA fine-tune
/// keeps its base frozen and trains only its adapters.
pub fn checkpoint_model(ckpt: &Checkpoint) -> Result<Transformer> {
    let model = Transformer::build(ckpt.config().clone(), &mut SourceBuilder::new(ckpt).trainable(true))?;
    if model.config().lora.is_some() {
        model.freeze_except(&LoraConfig::is_adapter_param);
        println!("LoRA checkpoint: training the adapters, the base stays frozen");
    }
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use trit::models::TransformerConfig;
    use trit::testing::TempDir;

    fn config(lora: Option<LoraConfig>) -> TransformerConfig {
        let mut c = TransformerConfig::new(16, 32, 2, 4, 2, 32);
        c.intermediate_size = 48;
        c.lora = lora;
        c
    }

    fn q_lora() -> LoraConfig {
        LoraConfig { rank: 2, alpha: 4.0, targets: vec!["q_proj".into()] }
    }

    #[test]
    fn lora_checkpoint_resumes_with_a_frozen_base() {
        let dir = TempDir::new("cli-resume");
        let path = dir.file("c.safetensors");
        Checkpoint::save(&path, &Transformer::new(config(Some(q_lora()))).unwrap(), None, 3, None).unwrap();
        let model = checkpoint_model(&Checkpoint::open(&path).unwrap()).unwrap();
        let trainable = model.trainable_parameters();
        assert_eq!(trainable.len(), 2 * 2, "A and B of q_proj in two layers");
        assert!(trainable.iter().all(|(n, _)| LoraConfig::is_adapter_param(n)));

        Checkpoint::save(&path, &Transformer::new(config(None)).unwrap(), None, 3, None).unwrap();
        let model = checkpoint_model(&Checkpoint::open(&path).unwrap()).unwrap();
        assert_eq!(model.trainable_parameters().len(), model.named_parameters().len());
    }
}

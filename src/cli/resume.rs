//! Continuing `trit train` runs from their checkpoints.

use std::path::{Path, PathBuf};

use trit::data::{DataLoader, TokenDataset};
use trit::io::{Checkpoint, SourceBuilder, TrainingState};
use trit::models::Transformer;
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

/// The model of a `trit train` checkpoint, ready to train.
pub fn checkpoint_model(ckpt: &Checkpoint) -> Result<Transformer> {
    Transformer::build(ckpt.config().clone(), &mut SourceBuilder::new(ckpt).trainable(true))
}

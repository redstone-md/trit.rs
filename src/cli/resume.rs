//! Continuing `trit train` and `trit finetune` runs from their checkpoints.

use std::path::{Path, PathBuf};

use trit::data::{DataLoader, Dataset};
use trit::io::{Checkpoint, SourceBuilder, TrainingState};
use trit::models::Transformer;
use trit::nn::{LoraConfig, Module};
use trit::optim::Optimizer;
use trit::{bail, Result, TritError};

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

    /// Fails when the checkpoint is past `steps`, the total of the run; one
    /// at `steps` leaves nothing to train, which a note says (the run then
    /// saves and exports the model as it is).
    pub fn check_steps(&self, steps: u64) -> Result<()> {
        let (at, path) = (self.state.step, self.path.display());
        if at > steps {
            bail!(
                Config,
                "{path} is at step {at}, beyond --steps {steps}: --steps is the total of the run, not the steps to add; \
                 pass more than {at} to train further"
            );
        }
        if at == steps {
            println!("note: {path} is at step {at}, the --steps of the run in all: nothing to train; pass more than {at} to train further");
        }
        Ok(())
    }

    /// Restore the optimiser and the position in the training data, then
    /// free the saved state (the optimiser holds its own copy).
    pub fn restore<D: Dataset>(self, optimizer: &mut dyn Optimizer, train: &mut DataLoader<D>) -> Result<()> {
        let restored = self.state.restore_optimizer(optimizer)?;
        let fresh = if restored { "" } else { " (no optimizer state saved: fresh moments)" };
        println!("resuming {} at step {}{fresh}", self.path.display(), optimizer.steps());
        match &self.state.data {
            Some(pos) => match train.seek(pos) {
                Ok(()) => {
                    println!("data: continuing at epoch {}, sample {} of {}", pos.epoch as u128 + 1, pos.cursor, pos.samples);
                    if pos.batch_size != train.batch_size() {
                        println!("note: batch size {} (the checkpoint was trained with {})", train.batch_size(), pos.batch_size);
                    }
                }
                Err(e) => eprintln!("{}", data_mismatch(e)),
            },
            None if optimizer.steps() > 0 => {
                eprintln!("warning: the checkpoint has no data position; the data restarts from its beginning")
            }
            None => {}
        }
        Ok(())
    }
}

/// The warning for a saved data position that does not fit the data (a
/// configuration error, which other flags may explain) or that this version
/// cannot continue (a format error).
fn data_mismatch(e: TritError) -> String {
    let reason = match e {
        TritError::Config(m) => format!("{m} (other --data or --sft, --seq-len, --val-fraction or --seed?)"),
        TritError::Format(m) => m,
        other => other.to_string(),
    };
    format!("warning: {reason}; the data restarts from its beginning")
}

/// The model of a `trit train` checkpoint, ready to train: a LoRA fine-tune
/// keeps its base frozen and trains only its adapters.
pub fn checkpoint_model(ckpt: &Checkpoint) -> Result<Transformer> {
    ckpt.check_complete()?;
    let model = Transformer::build(ckpt.config().clone(), &mut SourceBuilder::new(ckpt).trainable(true))?;
    if model.config().lora.is_some() {
        model.freeze_except(&LoraConfig::is_adapter_param);
        println!("LoRA checkpoint: training the adapters, the base stays frozen");
    }
    Ok(model)
}

/// Copy the tensors of a fine-tune checkpoint into `model`: its base model
/// with the checkpoint's adapters attached (`LoadOptions::resume`), into
/// which this copies the rest of a checkpoint of a whole model. Fails
/// unless the base model is the one the checkpoint was fine-tuned on.
pub fn load_adapters(model: &Transformer, path: &Path, ckpt: &Checkpoint) -> Result<()> {
    let report = model.load_state_dict(&ckpt.model_state()?, false)?;
    let missing: Vec<&String> = report.missing.iter().filter(|n| LoraConfig::is_adapter_param(n)).collect();
    if !missing.is_empty() || !report.unexpected.is_empty() {
        bail!(Config, "{} does not fit this base model: missing {missing:?}, unexpected {:?}", path.display(), report.unexpected);
    }
    if ckpt.saved_from(model) == Some(false) {
        bail!(
            Config,
            "{} was fine-tuned on another base model (its weights or configuration differ from this one); \
             resume it on the model it was trained on",
            path.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use trit::data::{DataPosition, TokenDataset};
    use trit::io::{export_trit, load_model, ExportOptions, LoadOptions};
    use trit::models::TransformerConfig;
    use trit::testing::TempDir;

    fn config(lora: Option<LoraConfig>) -> TransformerConfig {
        let mut c = TransformerConfig::new(16, 32, 2, 4, 2, 32);
        c.intermediate_size = 48;
        c.lora = lora;
        c
    }

    fn q_lora() -> LoraConfig {
        LoraConfig { rank: 2, alpha: 4.0, targets: vec!["q_proj".into()], layers: None }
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
        let ckpt = Checkpoint::open(&path).unwrap();
        let model = checkpoint_model(&ckpt).unwrap();
        assert_eq!(model.trainable_parameters().len(), model.named_parameters().len());
        let err = load_model(&path, &LoadOptions { resume: Some(path.clone()), ..Default::default() }).err().expect("no adapters");
        assert!(err.to_string().contains("has no LoRA adapters; continue it with `trit train --resume`"), "{err}");
    }

    #[test]
    fn data_mismatch_names_the_seeds() {
        let tokens = TokenDataset::from_tokens((0..64).collect(), 4);
        let pos = DataLoader::new(tokens.clone(), 2).shuffle(1234).position();
        let warning = data_mismatch(DataLoader::new(tokens.clone(), 2).shuffle(3).seek(&pos).unwrap_err());
        assert!(warning.starts_with("warning: the saved data position is for data shuffled with seed 1234, but"), "{warning}");
        assert!(warning.ends_with("--seed?); the data restarts from its beginning"), "{warning}");

        // No flag explains a position of a development version.
        let old = DataPosition { epoch: 1, order: 0, ..pos };
        let warning = data_mismatch(DataLoader::new(tokens, 2).shuffle(1234).seek(&old).unwrap_err());
        let expected = "warning: the saved data position comes from a development version of trit, which shuffled the epochs \
                        after the first in another order; the data restarts from its beginning";
        assert_eq!(warning, expected);
    }

    #[test]
    fn adapters_resume_only_on_a_matching_base() {
        let dir = TempDir::new("cli-adapters");
        let base = dir.file("base.trit");
        export_trit(&base, &Transformer::new(config(None)).unwrap(), None, &ExportOptions::default()).unwrap();
        let load = |base: &Path, lora| load_model(base, &LoadOptions { lora: Some(lora), ..Default::default() }).unwrap().model;
        let tuned = load(&base, q_lora());
        tuned.freeze_except(&LoraConfig::is_adapter_param);
        let path = dir.file("adapters.safetensors");
        Checkpoint::save(&path, &tuned, None, 3, None).unwrap();

        let ckpt = Checkpoint::open(&path).unwrap();
        assert!(checkpoint_model(&ckpt).err().expect("adapters alone").to_string().contains("--resume"));
        let resume = |base: &Path| load_model(base, &LoadOptions { resume: Some(path.clone()), ..Default::default() }).unwrap().model;
        let resumed = resume(&base);
        assert_eq!(resumed.config().lora, Some(q_lora()));
        load_adapters(&resumed, &path, &ckpt).unwrap();
        let other = LoraConfig { targets: vec!["v_proj".into()], ..q_lora() };
        assert!(load_adapters(&load(&base, other), &path, &ckpt).unwrap_err().to_string().contains("does not fit"));

        // Another base model of the same shapes takes the adapters, but is not the one they were trained on.
        let other = dir.file("other.trit");
        export_trit(&other, &Transformer::new(config(None)).unwrap(), None, &ExportOptions::default()).unwrap();
        let err = load_adapters(&resume(&other), &path, &ckpt).unwrap_err().to_string();
        assert!(err.contains("fine-tuned on another base model"), "{err}");
    }
}

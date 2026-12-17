//! Training a round's fresh LoRA adapter on its examples: only the replies
//! are learnt, one example per micro-batch, the loss averaged over the
//! reply tokens of each optimiser step.

use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::config::{count, ensure};
use crate::data::{DataLoader, Example, SftDataset};
use crate::memory::{MemoryBudget, TrainingFootprint, TrainingShape};
use crate::models::{Transformer, TransformerConfig};
use crate::nn::{LayerRange, LoraConfig, Module};
use crate::optim::{AdamW, AdamWConfig, CosineWithWarmup, UpdateRule};
use crate::train::{TrainEvent, Trainer, TrainerConfig};
use crate::{bail, Result};

/// How a round's adapter is trained.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AdapterTraining {
    /// LoRA rank.
    pub rank: usize,
    /// LoRA alpha (the update is scaled by `alpha / rank`).
    pub alpha: f32,
    /// Projections to adapt (default: the attention and MLP projections
    /// of every layer, [`AdapterTraining::TARGETS`]); empty: every
    /// projection, the output head included.
    pub targets: Vec<String>,
    /// Decoder layers to adapt (e.g. `14..`); none: every layer.
    pub layers: Option<LayerRange>,
    /// Peak learning rate.
    pub lr: f32,
    /// Final learning rate of the cosine schedule.
    pub min_lr: f32,
    /// Warm-up steps, at most a quarter of a round's (so that short rounds
    /// reach the peak learning rate).
    pub warmup: u64,
    /// AdamW weight decay (towards the base model).
    pub weight_decay: f32,
    /// Largest gradient norm (0: no clipping).
    pub grad_clip: f32,
    /// Examples per optimiser step (one per micro-batch).
    pub grad_accum: usize,
    /// Passes over the examples.
    pub epochs: usize,
    /// Passes over the examples when there are fewer than `small_examples`.
    pub small_epochs: usize,
    /// Below this many examples, train for `small_epochs`.
    pub small_examples: usize,
    /// Longest example in tokens; longer ones are left out.
    pub max_len: usize,
}

impl Default for AdapterTraining {
    fn default() -> Self {
        Self {
            rank: 16,
            alpha: 32.0,
            targets: Self::TARGETS.map(String::from).to_vec(),
            layers: None,
            lr: 3e-4,
            min_lr: 3e-5,
            warmup: 10,
            weight_decay: 0.0,
            grad_clip: 1.0,
            grad_accum: 8,
            epochs: 1,
            small_epochs: 2,
            small_examples: 150,
            max_len: 2048,
        }
    }
}

impl AdapterTraining {
    /// The projections adapted by default.
    pub const TARGETS: [&'static str; 7] = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];
    /// Largest rank.
    pub const MAX_RANK: usize = 4096;
    /// Most examples per optimiser step.
    pub const MAX_GRAD_ACCUM: usize = 4096;
    /// Most passes over the examples.
    pub const MAX_EPOCHS: usize = 1000;

    /// The adapters to train.
    pub fn lora(&self) -> LoraConfig {
        LoraConfig { rank: self.rank, alpha: self.alpha, targets: self.targets.clone(), layers: self.layers }
    }

    /// Optimiser steps for `examples` examples.
    pub fn steps(&self, examples: usize) -> u64 {
        let epochs = if examples < self.small_examples { self.small_epochs } else { self.epochs };
        (examples * epochs).div_ceil(self.grad_accum.max(1)) as u64
    }

    /// Warm-up steps of a run of `steps` steps.
    pub fn warmup_steps(&self, steps: u64) -> u64 {
        self.warmup.min(steps / 4)
    }

    /// Fails on settings that cannot train, or not in bounded memory.
    pub fn validate(&self) -> Result<()> {
        let number = |name: &str, v: f32, least: f32| {
            ensure(v.is_finite() && v >= least, || format!("train.{name} must be a finite number of at least {least}, not {v}"))
        };
        [
            count("train.rank", self.rank, Self::MAX_RANK),
            count("train.grad_accum", self.grad_accum, Self::MAX_GRAD_ACCUM),
            count("train.epochs", self.epochs, Self::MAX_EPOCHS),
            count("train.small_epochs", self.small_epochs, Self::MAX_EPOCHS),
            count("train.max_len", self.max_len, TransformerConfig::MAX_SEQ_LEN),
            ensure(self.lr > 0.0 && self.lr.is_finite(), || format!("train.lr must be a positive number, not {}", self.lr)),
            number("min_lr", self.min_lr, 0.0),
            number("weight_decay", self.weight_decay, 0.0),
            number("grad_clip", self.grad_clip, 0.0),
            self.lora().validate(),
        ]
        .into_iter()
        .collect()
    }
}

/// What a training run did.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TrainReport {
    /// Examples trained on.
    pub examples: usize,
    /// Examples left out for their length.
    pub skipped: usize,
    /// Optimiser steps.
    pub steps: u64,
    /// Reply tokens learnt per pass.
    pub tokens: usize,
    /// Mean loss of the first step.
    pub first_loss: f32,
    /// Mean loss of the last step.
    pub last_loss: f32,
    /// Wall-clock time.
    pub secs: f64,
}

/// Fails unless training adapters of rank `rank` on `examples` fits in
/// memory, judged on `model` with adapters of rank 1: the adapters grow
/// with their rank, so none of theirs needs to be allocated for the check.
pub fn check_adapter_memory(
    model: &Transformer,
    rank: usize,
    examples: &[Example],
    cfg: &AdapterTraining,
    budget: &MemoryBudget,
) -> Result<()> {
    model.freeze_except(&LoraConfig::is_adapter_param);
    let limit = cfg.max_len.min(model.config().max_seq_len + 1);
    let longest = examples.iter().map(|e| e.ids.len()).filter(|&n| n <= limit).max().unwrap_or(0);
    budget.check(footprint(model, model.num_trainable_parameters().saturating_mul(rank), longest), "adapter training")
}

/// Bytes of training `trainable` parameters of `model` on examples of at
/// most `longest` tokens.
fn footprint(model: &Transformer, trainable: usize, longest: usize) -> u64 {
    // Inputs are every token of an example but the last.
    let shape = TrainingShape { batch: 1, seq: longest.saturating_sub(1) };
    let latent = model.named_buffers().is_empty();
    TrainingFootprint::estimate(model.config(), shape, trainable, latent, AdamWConfig::SLOTS.len()).total()
}

/// Train the LoRA adapters of `model` (built with [`AdapterTraining::lora`],
/// everything else frozen here) on `examples`, shuffled with `seed`;
/// `log` sees a line per step.
pub fn train_adapter(
    model: &Transformer,
    examples: Vec<Example>,
    cfg: &AdapterTraining,
    seed: u64,
    mut log: impl FnMut(&str),
) -> Result<TrainReport> {
    let t0 = Instant::now();
    if model.config().moe.is_some() {
        bail!(Config, "mixture-of-experts models support inference only (LoRA training is not implemented)");
    }
    model.freeze_except(&LoraConfig::is_adapter_param);
    if model.num_trainable_parameters() == 0 {
        bail!(Config, "the LoRA targets {:?} name no projection of the model", cfg.targets);
    }
    let mut data = SftDataset::from_examples(examples);
    let skipped = data.retain_max_len(cfg.max_len.min(model.config().max_seq_len + 1));
    if data.examples().is_empty() {
        bail!(Config, "no example to train on ({skipped} longer than {} tokens)", cfg.max_len);
    }
    data.check_vocab(model.config().vocab_size)?;
    MemoryBudget::detect().check(footprint(model, model.num_trainable_parameters(), data.max_len()), "adapter training")?;

    let examples = data.examples().len();
    let (tokens, steps) = (data.num_supervised(), cfg.steps(examples));
    let optimizer =
        AdamW::for_model(model.trainable_parameters(), AdamWConfig { lr: cfg.lr, weight_decay: cfg.weight_decay, ..AdamWConfig::DEFAULT });
    let scheduler = CosineWithWarmup { max_lr: cfg.lr, min_lr: cfg.min_lr, warmup_steps: cfg.warmup_steps(steps), total_steps: steps };
    let tc = TrainerConfig {
        max_steps: steps,
        grad_accum: cfg.grad_accum,
        grad_clip: (cfg.grad_clip > 0.0).then_some(cfg.grad_clip),
        log_every: 1,
        eval_every: 0,
        eval_batches: 0,
        save_every: 0,
    };
    let mut loader = DataLoader::new(data, 1).shuffle(seed).drop_last(false);
    let mut trainer = Trainer::new(model, Box::new(optimizer), Box::new(scheduler), tc);
    let mut losses = Vec::new();
    trainer.fit(&mut loader, None, |event| {
        if let TrainEvent::Log(s) = event {
            losses.push(s.loss);
            log(&format!(
                "step {:>5}/{steps} | loss {:.4} | lr {:.2e} | grad {:.3} | {:.0} tok/s",
                s.step,
                s.loss,
                s.lr,
                s.grad_norm,
                s.tokens_per_sec()
            ));
        }
    })?;
    model.eval();
    let (first_loss, last_loss) = (losses.first().copied().unwrap_or(f32::NAN), losses.last().copied().unwrap_or(f32::NAN));
    Ok(TrainReport { examples, skipped, steps, tokens, first_loss, last_loss, secs: t0.elapsed().as_secs_f64() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_sets_get_more_epochs_and_short_runs_a_short_warmup() {
        let cfg = AdapterTraining::default();
        assert_eq!((cfg.steps(100), cfg.steps(150), cfg.steps(161), cfg.steps(0)), (25, 19, 21, 0));
        assert_eq!((cfg.warmup_steps(1), cfg.warmup_steps(25), cfg.warmup_steps(100)), (0, 6, 10));
        assert_eq!(cfg.lora().targets.len(), 7);
        assert_eq!((cfg.lora().rank, cfg.lora().scale()), (16, 2.0));
        cfg.validate().unwrap();
        assert!(AdapterTraining { grad_accum: 0, ..cfg.clone() }.validate().is_err());
        assert!(AdapterTraining { lr: 0.0, ..cfg.clone() }.validate().is_err());
        let err = |c: AdapterTraining| c.validate().unwrap_err().to_string();
        assert!(err(AdapterTraining { rank: 1 << 30, ..cfg.clone() }).contains("train.rank must be from 1 to 4096"));
        assert!(err(AdapterTraining { grad_accum: 1 << 40, ..cfg.clone() }).contains("train.grad_accum must be from 1 to 4096"));
        assert!(err(AdapterTraining { max_len: usize::MAX, ..cfg.clone() }).contains("train.max_len"));
        assert!(err(AdapterTraining { weight_decay: f32::NAN, ..cfg }).contains("train.weight_decay"));
    }

    /// Adapters grow with their rank, so the memory of training them is
    /// known from adapters of rank 1, before those of the rank asked for
    /// are allocated.
    #[test]
    fn adapter_memory_is_checked_on_adapters_of_rank_one() {
        let model = |rank| {
            let mut c = TransformerConfig::new(17, 16, 2, 4, 2, 32);
            c.intermediate_size = 24;
            c.lora = Some(LoraConfig { rank, ..AdapterTraining::default().lora() });
            let m = Transformer::new(c).unwrap();
            m.freeze_except(&LoraConfig::is_adapter_param);
            m
        };
        let (one, cfg) = (model(1), AdapterTraining::default());
        assert_eq!(one.num_trainable_parameters() * 8, model(8).num_trainable_parameters());
        let examples = [Example::new(&[1, 2, 3], &[4, 5]), Example::new(&[1; 25], &[2])];
        let bytes = |rank: usize| footprint(&one, one.num_trainable_parameters() * rank, 5);
        let budget = MemoryBudget { total: bytes(64), available: bytes(64) };
        check_adapter_memory(&one, 64, &examples, &AdapterTraining { max_len: 16, ..cfg.clone() }, &budget).unwrap();
        // The longest example counts, unless it is left out for its length.
        assert!(check_adapter_memory(&one, 64, &examples, &cfg, &budget).is_err());
        let err = check_adapter_memory(&one, 4096, &examples, &AdapterTraining { max_len: 16, ..cfg }, &budget).unwrap_err();
        assert!(err.to_string().contains("adapter training"), "{err}");
    }
}

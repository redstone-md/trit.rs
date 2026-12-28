//! Flags of `trit train` and `trit finetune`.

use std::path::PathBuf;

use clap::builder::PossibleValuesParser;
use clap::Args;

use super::super::common::ModelArgs;
use super::super::parse::{context_length, finite, fraction, grad_accum, non_negative, positive};
use super::super::template::TemplateArgs;
use trit::models::preset_names;
use trit::nn::{LayerRange, LoraConfig};
use trit::optim::{AdamWConfig, CosineWithWarmup};
use trit::train::TrainerConfig;
use trit::{bail, Result};

/// Batching and the validation split.
#[derive(Args, Clone)]
pub struct DataArgs {
    /// Training sequence length (`--sft` examples longer than it are skipped).
    #[arg(long, default_value_t = 256, value_parser = positive)]
    pub seq_len: usize,
    #[arg(short, long, default_value_t = 8, value_parser = positive)]
    pub batch_size: usize,
    /// Fraction of tokens (or `--sft` examples) held out for validation.
    #[arg(long, default_value_t = 0.05, value_parser = fraction)]
    pub val_fraction: f32,
    #[arg(long, default_value_t = 1234)]
    pub seed: u64,
}

/// Peak learning rate of CLI runs (small ternary models tolerate a higher
/// rate than the library-wide AdamW default).
const CLI_PEAK_LR: f32 = 2e-3;
/// Validation batches per evaluation in CLI runs.
const CLI_EVAL_BATCHES: usize = 16;
/// Warm-up steps of CLI runs, at most a quarter of theirs.
const CLI_WARMUP: u64 = 100;
/// The default final learning rate is the peak one divided by this.
const CLI_LR_DECAY: f32 = 10.0;

#[derive(Args, Clone)]
pub struct OptimArgs {
    /// Optimiser steps of the whole run: a resumed run continues up to this
    /// total, it does not add as many.
    #[arg(long, default_value_t = TrainerConfig::DEFAULT.max_steps)]
    pub steps: u64,
    /// Peak learning rate.
    #[arg(long, default_value_t = CLI_PEAK_LR, value_parser = non_negative)]
    pub lr: f32,
    /// Final learning rate of the cosine schedule, at most --lr (default: a
    /// tenth of --lr).
    #[arg(long, value_parser = non_negative)]
    pub min_lr: Option<f32>,
    /// Warm-up steps (default: 100, at most a quarter of --steps, so that
    /// short runs reach the peak learning rate).
    #[arg(long)]
    pub warmup: Option<u64>,
    #[arg(long, default_value_t = AdamWConfig::DEFAULT.weight_decay, value_parser = non_negative)]
    pub weight_decay: f32,
    /// Micro-batches per optimiser step.
    #[arg(long, default_value_t = TrainerConfig::DEFAULT.grad_accum, value_parser = grad_accum)]
    pub grad_accum: usize,
    /// Max gradient norm (0 disables clipping).
    #[arg(long, default_value_t = TrainerConfig::DEFAULT.grad_clip.unwrap_or(0.0), value_parser = non_negative)]
    pub grad_clip: f32,
    #[arg(long, default_value_t = TrainerConfig::DEFAULT.log_every)]
    pub log_every: u64,
    #[arg(long, default_value_t = 200)]
    pub eval_every: u64,
    #[arg(long, default_value_t = CLI_EVAL_BATCHES, value_parser = positive)]
    pub eval_batches: usize,
    #[arg(long, default_value_t = 500)]
    pub save_every: u64,
}

impl OptimArgs {
    /// The learning rate schedule: warm-up, then cosine decay to the final
    /// rate, which never rises. Fails when an explicit --min-lr is above
    /// --lr; warns when an explicit --warmup leaves no step at the peak.
    pub fn schedule(&self) -> Result<CosineWithWarmup> {
        let min_lr = self.min_lr.unwrap_or(self.lr / CLI_LR_DECAY);
        if min_lr > self.lr {
            bail!(Config, "--min-lr {min_lr} is above --lr {}: the learning rate would rise as it decays", self.lr);
        }
        let warmup = match self.warmup {
            Some(w) => {
                if w >= self.steps {
                    eprintln!("warning: --warmup {w} is not below --steps {}: the learning rate never reaches --lr", self.steps);
                }
                w
            }
            None => CosineWithWarmup::capped_warmup(CLI_WARMUP, self.steps),
        };
        Ok(CosineWithWarmup { max_lr: self.lr, min_lr, warmup_steps: warmup, total_steps: self.steps })
    }
}

#[derive(Args)]
pub struct TrainArgs {
    /// Token stream produced by `trit tokenize`.
    #[arg(short, long)]
    pub data: PathBuf,
    #[command(flatten)]
    pub batching: DataArgs,
    #[command(flatten)]
    pub optim: OptimArgs,
    /// Size preset.
    #[arg(long, default_value = "tiny", value_parser = PossibleValuesParser::new(preset_names()), conflicts_with = "resume")]
    pub preset: String,
    /// Model config JSON (overrides --preset).
    #[arg(long, conflicts_with = "resume")]
    pub config: Option<PathBuf>,
    /// Tokenizer JSON, or a model whose tokenizer to use (embedded into
    /// checkpoints and the exported model).
    #[arg(long, conflicts_with = "resume")]
    pub tokenizer: Option<PathBuf>,
    /// Context length of the model.
    #[arg(long, value_parser = context_length, conflicts_with = "resume")]
    pub ctx: Option<usize>,
    /// Use full-precision projections instead of ternary ones.
    #[arg(long, conflicts_with = "resume")]
    pub dense: bool,
    /// Keep activations in f32 (W1.58A32 instead of W1.58A8).
    #[arg(long, conflicts_with = "resume")]
    pub no_act_quant: bool,
    #[arg(long, default_value_t = 0.0, value_parser = fraction, conflicts_with = "resume")]
    pub dropout: f32,
    /// Resume from a checkpoint, with its model settings (the flags that
    /// describe a new model conflict with it) up to --steps in all.
    #[arg(long)]
    pub resume: Option<PathBuf>,
    /// Output directory.
    #[arg(short, long, default_value = "runs/trit")]
    pub out: PathBuf,
}

/// What `trit finetune` learns from.
#[derive(Args)]
#[group(required = true, multiple = false)]
pub struct FinetuneData {
    /// Token stream produced by `trit tokenize` (every token is learnt).
    #[arg(short, long)]
    pub data: Option<PathBuf>,
    /// Supervised fine-tuning examples, one JSON object per line:
    /// `{"messages": [..]}` (an OpenAI chat laid out with the chat template,
    /// its last message the reply to learn), `{"prompt": "..",
    /// "completion": ".."}` (text as it is) or `{"prompt_ids": [..],
    /// "completion_ids": [..]}`. Only the completions are learnt.
    #[arg(long)]
    pub sft: Option<PathBuf>,
}

#[derive(Args)]
// The chat template flags only lay out `--sft` conversations, so they
// conflict with `--data` (with `--sft` required in its place, clap would
// accept a missing `--sft` once `--data` excludes it). `--no-think` is named
// on its own, see `GenerateArgs`.
#[command(mut_group("LayoutArgs", |g| g.conflicts_with("data")), mut_arg("no_think", |a| a.conflicts_with("data")))]
pub struct FinetuneArgs {
    #[command(flatten)]
    pub model: ModelArgs,
    #[command(flatten)]
    pub source: FinetuneData,
    #[command(flatten)]
    pub batching: DataArgs,
    #[command(flatten, next_help_heading = "Chat template (with --sft only)")]
    pub template: TemplateArgs,
    #[command(flatten)]
    pub optim: OptimArgs,
    /// Rank of new adapters (`--resume` and an `--adapter` keep their own
    /// settings).
    #[arg(long, default_value_t = LoraConfig::default().rank, conflicts_with_all = ["resume", "adapter"])]
    pub rank: usize,
    #[arg(long, default_value_t = LoraConfig::default().alpha, value_parser = finite, conflicts_with_all = ["resume", "adapter"])]
    pub alpha: f32,
    /// Projections to adapt, e.g. `q_proj,v_proj`, or `all` for every
    /// projection (default: the attention projections q/k/v/o_proj).
    #[arg(long, value_delimiter = ',', conflicts_with_all = ["resume", "adapter"])]
    pub targets: Option<Vec<String>>,
    /// Continue a fine-tune of the same base model from its checkpoint
    /// (adapters, optimizer state, step and data position), with the
    /// checkpoint's rank, alpha, targets and layer range.
    #[arg(long, conflicts_with = "adapter")]
    pub resume: Option<PathBuf>,
    /// Decoder layers to adapt, e.g. `14..` for the upper half of a 28-layer
    /// model (default: every layer). Back-propagation stops below the first
    /// adapted layer, so higher ranges train faster in less memory.
    #[arg(long, value_name = "RANGE", conflicts_with_all = ["resume", "adapter"])]
    pub lora_layers: Option<LayerRange>,
    /// Output directory.
    #[arg(short, long, default_value = "runs/lora")]
    pub out: PathBuf,
    /// Save the trained adapter alone to this file, at every save (megabytes,
    /// applied to the model with `--adapter`), instead of the whole adapted
    /// model to `--out`.
    #[arg(long, value_name = "FILE", conflicts_with = "out")]
    pub adapter_out: Option<PathBuf>,
}

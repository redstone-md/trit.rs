//! `trit train` and `trit finetune`.

use std::path::{Path, PathBuf};

use clap::builder::PossibleValuesParser;
use clap::Args;

use super::common::{describe, ModelArgs};
use super::loaders::Loaders;
use super::parse::{context_length, finite, fraction, non_negative, positive};
use super::resume::{checkpoint_model, load_adapters, Resume};
use super::template::TemplateArgs;
use trit::data::{Batch, Collate, DataPosition, Dataset, SftEncoder, TokenDataset};
use trit::io::{export_trit, load_tokenizer, save_adapter, Checkpoint, ExportOptions, LoadOptions};
use trit::memory::{format_bytes, MemoryBudget, TrainingFootprint, TrainingShape};
use trit::models::{preset_names, Transformer, TransformerConfig};
use trit::nn::{LayerRange, LoraConfig, Module, ProjectionKind};
use trit::optim::{AdamW, AdamWConfig, CosineWithWarmup, Optimizer, UpdateRule};
use trit::storage::{check_writable, read_json};
use trit::tokenizer::{AnyTokenizer, Tokenizer};
use trit::train::{TrainEvent, Trainer, TrainerConfig};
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

#[derive(Args, Clone)]
pub struct OptimArgs {
    #[arg(long, default_value_t = TrainerConfig::DEFAULT.max_steps)]
    pub steps: u64,
    /// Peak learning rate.
    #[arg(long, default_value_t = CLI_PEAK_LR, value_parser = non_negative)]
    pub lr: f32,
    /// Final learning rate of the cosine schedule.
    #[arg(long, default_value_t = 2e-4, value_parser = non_negative)]
    pub min_lr: f32,
    #[arg(long, default_value_t = 100)]
    pub warmup: u64,
    #[arg(long, default_value_t = AdamWConfig::DEFAULT.weight_decay, value_parser = non_negative)]
    pub weight_decay: f32,
    #[arg(long, default_value_t = TrainerConfig::DEFAULT.grad_accum, value_parser = positive)]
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
    #[arg(long, default_value = "tiny", value_parser = PossibleValuesParser::new(preset_names()))]
    pub preset: String,
    /// Model config JSON (overrides --preset).
    #[arg(long)]
    pub config: Option<PathBuf>,
    /// Tokenizer JSON, or a model whose tokenizer to use (embedded into
    /// checkpoints and the exported model).
    #[arg(long)]
    pub tokenizer: Option<PathBuf>,
    /// Context length of the model.
    #[arg(long, value_parser = context_length)]
    pub ctx: Option<usize>,
    /// Use full-precision projections instead of ternary ones.
    #[arg(long)]
    pub dense: bool,
    /// Keep activations in f32 (W1.58A32 instead of W1.58A8).
    #[arg(long)]
    pub no_act_quant: bool,
    #[arg(long, default_value_t = 0.0, value_parser = fraction)]
    pub dropout: f32,
    /// Resume from a checkpoint.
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

/// The configuration of a new model for `vocab` tokens: that of `--config`
/// or `--preset`, changed by the other flags.
fn build_config(a: &TrainArgs, vocab: usize) -> Result<TransformerConfig> {
    let mut cfg = match &a.config {
        Some(p) => read_json(p)?,
        None => TransformerConfig::preset(&a.preset, vocab)?,
    };
    cfg.vocab_size = cfg.vocab_size.max(vocab);
    if let Some(ctx) = a.ctx {
        cfg.max_seq_len = ctx;
    }
    if a.dense {
        cfg.projection = ProjectionKind::Dense;
    }
    if a.no_act_quant {
        cfg.quantize_activations = false;
    }
    cfg.dropout = a.dropout;
    // The parsers of the flags refuse every value that the configuration
    // does, and a larger vocabulary invalidates none: what it refuses comes
    // from a `--config` file.
    cfg.validate().map_err(|e| match &a.config {
        Some(p) => e.at(p),
        None => e,
    })?;
    Ok(cfg)
}

pub fn train(a: TrainArgs) -> Result<()> {
    trit::manual_seed(a.batching.seed);
    let (model, tokenizer, resume) = match &a.resume {
        Some(path) => {
            let ckpt = Checkpoint::open(path)?;
            (checkpoint_model(&ckpt)?, ckpt.tokenizer()?, Some(Resume::new(path, &ckpt)?))
        }
        None => {
            let tokenizer = a.tokenizer.as_ref().map(load_tokenizer).transpose()?;
            let vocab = match &tokenizer {
                Some(t) => t.vocab_size(),
                None => TokenDataset::open(&a.data, 1)?.max_token().map_or(1, |m| m as usize + 1),
            };
            (Transformer::new(build_config(&a, vocab)?)?, tokenizer, None)
        }
    };
    check_trainable(model.config())?;
    let loaders = Loaders::tokens(&a.data, &a.batching, model.config())?;
    run_training(&model, tokenizer.as_ref(), loaders, &a.batching, &a.optim, Saves::Model(&a.out), resume)
}

pub fn finetune(a: FinetuneArgs) -> Result<()> {
    trit::manual_seed(a.batching.seed);
    let ckpt = a.resume.as_ref().map(|path| Checkpoint::open(path).map(|c| (path, c))).transpose()?;
    // An `--adapter` brings its settings along and is trained further, and
    // so do the adapters of a checkpoint, which replace any the model
    // stores, as those of an `--adapter` did when the run started.
    let train_adapter = a.model.adapter.is_some();
    let lora = (ckpt.is_none() && !train_adapter).then(|| LoraConfig {
        rank: a.rank,
        alpha: a.alpha,
        targets: lora_targets(a.targets.as_deref()),
        layers: a.lora_layers,
    });
    let opts = LoadOptions { lora, train_adapter, resume: a.resume.clone(), no_vision: true, ..Default::default() };
    let (loaded, tokenizer) = a.model.load(&opts)?;
    let model = loaded.model;
    check_trainable(model.config())?;
    let resume = ckpt.map(|(path, ckpt)| load_adapters(&model, path, &ckpt).and_then(|()| Resume::new(path, &ckpt))).transpose()?;
    model.freeze_except(&LoraConfig::is_adapter_param);
    if model.num_trainable_parameters() == 0 {
        let adapters = model.config().lora.as_ref().map(ToString::to_string).unwrap_or_default();
        bail!(
            Config,
            "LoRA adapters ({adapters}) leave nothing to train (see --targets, e.g. q_proj, gate_proj or all, and --lora-layers)"
        );
    }
    let (tokenizer, cfg) = (tokenizer.as_ref(), model.config());
    let saves = a.adapter_out.as_deref().map_or(Saves::Model(&a.out), Saves::Adapter);
    match (&a.source.data, &a.source.sft) {
        (_, Some(path)) => {
            let encoder = tokenizer.map(|t| SftEncoder::new(t, a.template.resolve(t)));
            let loaders = Loaders::sft(path, &a.batching, cfg, encoder.as_ref())?;
            run_training(&model, tokenizer, loaders, &a.batching, &a.optim, saves, resume)
        }
        (Some(path), None) => {
            run_training(&model, tokenizer, Loaders::tokens(path, &a.batching, cfg)?, &a.batching, &a.optim, saves, resume)
        }
        (None, None) => bail!(Config, "pass --data or --sft"),
    }
}

/// What a training run saves, and where.
#[derive(Clone, Copy)]
enum Saves<'a> {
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
    fn prepare(self) -> Result<()> {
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
    fn save(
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

/// `--targets` as [`LoraConfig::targets`]: the default attention
/// projections without the flag, every projection (no names) for `all`.
fn lora_targets(targets: Option<&[String]>) -> Vec<String> {
    match targets {
        None => LoraConfig::default().targets,
        Some(names) if names.iter().any(|n| n.trim() == "all") => Vec::new(),
        Some(names) => names.iter().map(|n| n.trim().to_string()).collect(),
    }
}

/// Fails for architectures that can only run inference.
fn check_trainable(cfg: &TransformerConfig) -> Result<()> {
    if cfg.moe.is_some() {
        bail!(Config, "mixture-of-experts models support inference only (training and LoRA fine-tuning are not implemented)");
    }
    Ok(())
}

/// Shared optimisation loop of `train` and `finetune`.
fn run_training<D: Dataset>(
    model: &Transformer,
    tokenizer: Option<&AnyTokenizer>,
    loaders: Loaders<D>,
    data: &DataArgs,
    o: &OptimArgs,
    saves: Saves<'_>,
    resume: Option<Resume>,
) -> Result<()>
where
    Batch: Collate<D::Item, Output = Batch>,
{
    saves.prepare()?;
    let cfg = model.config();
    let Loaders { mut train, mut val, seq, summary } = loaders;
    let budget = MemoryBudget::detect();
    let shape = TrainingShape { batch: data.batch_size, seq };
    let latent = model.named_buffers().is_empty();
    let footprint = TrainingFootprint::estimate(cfg, shape, model.num_trainable_parameters(), latent, AdamWConfig::SLOTS.len());
    budget.check(footprint.total(), "training (weights, optimizer, activations)")?;

    println!("model: {}", describe(model));
    println!(
        "data: {summary}, batch {}×{} (accum)\nmemory: {} of {}",
        data.batch_size,
        o.grad_accum,
        footprint.summary(),
        budget.summary()
    );

    let mut optimizer =
        AdamW::for_model(model.trainable_parameters(), AdamWConfig { lr: o.lr, weight_decay: o.weight_decay, ..AdamWConfig::DEFAULT });
    if let Some(resume) = resume {
        resume.restore(&mut optimizer, &mut train)?;
    }
    let scheduler = CosineWithWarmup { max_lr: o.lr, min_lr: o.min_lr, warmup_steps: o.warmup, total_steps: o.steps };
    let tc = TrainerConfig {
        max_steps: o.steps,
        grad_accum: o.grad_accum,
        grad_clip: (o.grad_clip > 0.0).then_some(o.grad_clip),
        log_every: o.log_every,
        eval_every: o.eval_every,
        eval_batches: o.eval_batches,
        save_every: o.save_every,
    };
    let has_val = !val.is_empty();
    let mut trainer = Trainer::new(model, Box::new(optimizer), Box::new(scheduler), tc);
    let mut failure = None;

    let fitted = trainer.fit(&mut train, has_val.then_some(&mut val), |event| match event {
        TrainEvent::Log(s) => println!(
            "step {:>6} | loss {:.4} | lr {:.2e} | grad {:.3} | {:.0} tok/s",
            s.step,
            s.loss,
            s.lr,
            s.grad_norm,
            s.tokens_per_sec()
        ),
        TrainEvent::Eval(e) => println!("eval   {:>6} | loss {:.4} | ppl {:.2}", e.step, e.loss, e.perplexity()),
        TrainEvent::Save { step, optimizer, last, data } => {
            if let Err(e) = saves.save(model, tokenizer, optimizer, step, &data, last) {
                if !last {
                    eprintln!("warning: saving at step {step} failed, training continues: {e}");
                }
                failure.get_or_insert(e);
            }
        }
    });
    // A failed periodic save was reported when it happened: an error of the
    // run itself comes first.
    fitted?;
    failure.map_or(Ok(()), Err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Finetune {
        #[command(flatten)]
        args: FinetuneArgs,
    }

    #[derive(Parser)]
    struct Train {
        #[command(flatten)]
        args: TrainArgs,
    }

    #[test]
    fn new_models_take_only_valid_context_lengths_and_dropouts() {
        let parse = |flag: &str| Train::try_parse_from(["train", "-d", "t.bin", flag]);
        let max = TransformerConfig::MAX_SEQ_LEN;
        assert!(parse(&format!("--ctx={max}")).is_ok() && parse("--dropout=0.5").is_ok());
        for bad in [format!("--ctx={}", max + 1), "--ctx=0".into(), "--dropout=1".into(), "--dropout=nan".into()] {
            assert_eq!(parse(&bad).err().expect(&bad).kind(), clap::error::ErrorKind::ValueValidation, "{bad}");
        }
    }

    #[test]
    fn rates_must_be_finite_and_not_negative() {
        assert_eq!(non_negative("2e-3"), Ok(2e-3));
        assert_eq!(non_negative("0"), Ok(0.0));
        for bad in ["nan", "inf", "-1e-3", "1e39", "fast"] {
            assert!(non_negative(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn lora_alpha_must_be_finite() {
        let parse = |alpha: &str| Finetune::try_parse_from(["finetune", "-m", "base.trit", "-d", "data.bin", &format!("--alpha={alpha}")]);
        assert_eq!(parse("-8").unwrap().args.alpha, -8.0);
        for bad in ["nan", "inf", "-inf", "1e39"] {
            assert_eq!(parse(bad).err().expect(bad).kind(), clap::error::ErrorKind::ValueValidation, "{bad}");
        }
    }

    #[test]
    fn resumed_fine_tune_takes_its_adapters_from_the_checkpoint() {
        let parse = |extra: &[&str]| Finetune::try_parse_from([&["finetune", "-m", "base.trit", "-d", "data.bin"], extra].concat());
        assert!(parse(&["--resume", "c.safetensors"]).is_ok());
        assert!(parse(&["--rank", "4", "--targets", "q_proj"]).is_ok());
        let settings = [["--rank", "4"], ["--alpha", "8"], ["--targets", "q_proj"], ["--targets", "all"], ["--lora-layers", "1.."]];
        // The checkpoint holds the adapters to train: no --adapter either.
        for flag in settings.into_iter().chain([["--adapter", "a.safetensors"]]) {
            let err = parse(&[&["--resume", "c.safetensors"], &flag[..]].concat()).err().expect("conflict");
            assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict, "{flag:?}");
        }
        // The data is given again: a checkpoint keeps only its position in it.
        let err = Finetune::try_parse_from(["finetune", "-m", "base.trit", "--resume", "c.safetensors"]).err().expect("no data");
        assert_eq!(err.kind(), clap::error::ErrorKind::MissingRequiredArgument);
    }

    #[test]
    fn chat_template_flags_of_finetune_need_sft_data() {
        let parse = |args: &str| Finetune::try_parse_from(["finetune", "-m", "m.trit"].into_iter().chain(args.split_whitespace()));
        for flag in ["--no-think", "--template plain", "--user-prefix Q:", "--assistant-prefix A:"] {
            let err = parse(&format!("-d t.bin {flag}")).err().expect(flag);
            assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict, "{flag}");
            assert!(parse(&format!("--sft d.jsonl {flag}")).is_ok(), "{flag}");
        }
    }
}

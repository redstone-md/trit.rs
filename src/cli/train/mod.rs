//! `trit train` and `trit finetune`.

use super::common::describe;
use super::loaders::Loaders;
use super::resume::{checkpoint_model, load_adapters, Resume};
use trit::data::{Batch, Collate, Dataset, SftEncoder, TokenDataset};
use trit::io::{load_tokenizer, Checkpoint, LoadOptions};
use trit::memory::{MemoryBudget, TrainingFootprint, TrainingShape};
use trit::models::{Transformer, TransformerConfig};
use trit::nn::{LoraConfig, Module, ProjectionKind};
use trit::optim::{AdamW, AdamWConfig, UpdateRule};
use trit::storage::read_json;
use trit::tokenizer::{AnyTokenizer, Tokenizer};
use trit::train::{TrainEvent, Trainer, TrainerConfig};
use trit::{bail, Result};

mod args;
mod saves;

pub use args::{DataArgs, FinetuneArgs, OptimArgs, TrainArgs};
use saves::Saves;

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
    if let Some(lora) = lora.as_ref().filter(|l| l.rank > UNCHECKED_RANK) {
        check_adapters_fit(&a, lora)?;
        // The adapters start as they would without the check.
        trit::manual_seed(a.batching.seed);
    }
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

/// Largest rank whose adapters are allocated unchecked: they are small next
/// to the model, which is then loaded only once.
const UNCHECKED_RANK: usize = 64;

/// Fails unless training adapters of `lora` can fit in memory at all, before
/// they are allocated: judged on the model with adapters of rank 1 and on
/// micro-batches of one token ([`run_training`] checks those of the run).
fn check_adapters_fit(a: &FinetuneArgs, lora: &LoraConfig) -> Result<()> {
    lora.validate()?;
    let one = LoraConfig { rank: 1, ..lora.clone() };
    let opts = LoadOptions { lora: Some(one), fresh_adapters: true, no_vision: true, ..Default::default() };
    let model = a.model.load(&opts)?.0.model;
    check_trainable(model.config())?;
    model.freeze_except(&LoraConfig::is_adapter_param);
    let trainable = model.num_trainable_parameters() * lora.rank;
    let footprint = TrainingFootprint::for_model(&model, TrainingShape { batch: 1, seq: 1 }, trainable, AdamWConfig::SLOTS.len());
    MemoryBudget::detect().check(footprint.beyond_loaded(), &format!("training adapters of rank {}", lora.rank))
}

/// `--targets` as [`LoraConfig::targets`]: the default attention
/// projections without the flag, every projection (no names) for `all`.
fn lora_targets(targets: Option<&[String]>) -> Vec<String> {
    targets.map_or_else(|| LoraConfig::default().targets, LoraConfig::targets_from)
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
    if let Some(resume) = &resume {
        resume.check_steps(o.steps)?;
    }
    let scheduler = o.schedule()?;
    saves.prepare()?;
    let Loaders { mut train, mut val, seq, summary } = loaders;
    let budget = MemoryBudget::detect();
    let shape = TrainingShape { batch: data.batch_size, seq };
    let footprint = TrainingFootprint::for_model(model, shape, model.num_trainable_parameters(), AdamWConfig::SLOTS.len());
    budget.check(footprint.beyond_loaded(), "training (optimizer, activations, gradients, weights mapped from the file)")?;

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
    let tc = TrainerConfig {
        max_steps: o.steps,
        grad_accum: o.grad_accum,
        grad_clip: (o.grad_clip > 0.0).then_some(o.grad_clip),
        log_every: o.log_every,
        eval_every: o.eval_every,
        eval_batches: o.eval_batches,
        save_every: o.save_every,
        // Dropout masks drawn from the step: a resumed run draws those of
        // an uninterrupted one. Without dropout nothing is drawn.
        seed: (model.config().dropout > 0.0).then_some(data.seed),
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
mod tests;

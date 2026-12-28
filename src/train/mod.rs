//! Training loop: gradient accumulation, clipping, LR scheduling, evaluation
//! and checkpoint hooks.
//!
//! The loop is generic over the samples of a [`Dataset`]: anything
//! [`Batch`] collates, such as token windows of language modelling or
//! [`Example`](crate::data::Example)s of supervised fine-tuning whose
//! prompts do not count towards the loss.

use std::time::Instant;

use crate::data::{Batch, Collate, DataLoader, DataPosition, Dataset};
use crate::models::Transformer;
use crate::nn::Module;
use crate::optim::{clip_grad_norm, grad_norm, LrScheduler, Optimizer};
use crate::rng::{manual_seed, splitmix64};
use crate::stats::per_second;
use crate::tensor::{no_grad, Tensor};
use crate::{bail, Result};

/// Consecutive steps with a non-finite gradient norm after which
/// [`Trainer::fit`] gives up: the run has diverged, and more batches only burn time.
pub const MAX_NONFINITE_STEPS: u64 = 20;

/// A model that can compute a scalar training loss for a batch.
pub trait LossModel: Module {
    fn loss(&self, batch: &Batch) -> Tensor;
}

impl LossModel for Transformer {
    fn loss(&self, batch: &Batch) -> Tensor {
        Transformer::loss(self, batch)
    }
}

#[derive(Debug, Clone)]
pub struct TrainerConfig {
    pub max_steps: u64,
    /// Micro-batches accumulated per optimiser step.
    pub grad_accum: usize,
    pub grad_clip: Option<f32>,
    pub log_every: u64,
    /// Evaluate every N steps (0 = never).
    pub eval_every: u64,
    pub eval_batches: usize,
    /// Emit a save event every N steps (0 = only at the end).
    pub save_every: u64,
    /// Reseed the random generator of the training thread before every
    /// step from this seed and the step ([`splitmix64`]), so that the
    /// dropout masks of a step do not depend on the steps run before it in
    /// the same process: a resumed run draws those of an uninterrupted one.
    /// `None` leaves the generator alone.
    pub seed: Option<u64>,
}

impl TrainerConfig {
    pub const DEFAULT: Self = Self {
        max_steps: 1000,
        grad_accum: 1,
        grad_clip: Some(1.0),
        log_every: 10,
        eval_every: 0,
        eval_batches: 8,
        save_every: 0,
        seed: None,
    };
}

impl Default for TrainerConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Metrics of one optimiser step.
#[derive(Debug, Clone)]
pub struct StepStats {
    pub step: u64,
    /// Mean loss over the targets that count of all micro-batches.
    pub loss: f32,
    pub lr: f32,
    pub grad_norm: f32,
    /// Input positions processed (prompts and padding included).
    pub tokens: usize,
    pub secs: f64,
}

impl StepStats {
    pub fn tokens_per_sec(&self) -> f64 {
        per_second(self.tokens, self.secs)
    }
}

/// Validation metrics.
#[derive(Debug, Clone)]
pub struct EvalStats {
    pub step: u64,
    pub loss: f32,
    /// Targets scored (those that count towards the loss).
    pub tokens: usize,
    pub secs: f64,
}

impl EvalStats {
    pub fn tokens_per_sec(&self) -> f64 {
        per_second(self.tokens, self.secs)
    }

    pub fn perplexity(&self) -> f32 {
        self.loss.exp()
    }
}

/// Notifications emitted by [`Trainer::fit`].
pub enum TrainEvent<'a> {
    /// Logged every `log_every` steps (losses averaged over the interval).
    Log(&'a StepStats),
    Eval(&'a EvalStats),
    /// Time to persist the model (periodic and final).
    Save {
        step: u64,
        optimizer: &'a dyn Optimizer,
        last: bool,
        /// Where the training data stream continues (for resuming).
        data: DataPosition,
    },
}

/// Drives optimisation of a [`LossModel`].
pub struct Trainer<'m, M: LossModel> {
    model: &'m M,
    optimizer: Box<dyn Optimizer>,
    scheduler: Box<dyn LrScheduler>,
    cfg: TrainerConfig,
}

impl<'m, M: LossModel> Trainer<'m, M> {
    pub fn new(model: &'m M, optimizer: Box<dyn Optimizer>, scheduler: Box<dyn LrScheduler>, cfg: TrainerConfig) -> Self {
        assert!(cfg.grad_accum > 0, "grad_accum must be positive");
        Self { model, optimizer, scheduler, cfg }
    }

    pub fn optimizer(&self) -> &dyn Optimizer {
        self.optimizer.as_ref()
    }

    pub fn optimizer_mut(&mut self) -> &mut dyn Optimizer {
        self.optimizer.as_mut()
    }

    pub fn config(&self) -> &TrainerConfig {
        &self.cfg
    }

    /// Completed optimiser steps.
    pub fn step(&self) -> u64 {
        self.optimizer.steps()
    }

    /// One optimiser step over `micro_batches` (gradient accumulation).
    ///
    /// The gradient is that of the mean loss over all targets that count:
    /// every micro-batch is weighted by its share of them (equal shares for
    /// token windows of one length), so an example with a long completion
    /// weighs as much as several short ones.
    pub fn train_step(&mut self, micro_batches: &[Batch]) -> StepStats {
        let t0 = Instant::now();
        let step = self.optimizer.steps();
        if let Some(seed) = self.cfg.seed {
            manual_seed(splitmix64(seed, step + 1));
        }
        let lr = self.scheduler.lr(step);
        self.optimizer.set_learning_rate(lr);
        self.model.train();
        self.optimizer.zero_grad();

        let counted: usize = micro_batches.iter().map(Batch::num_tokens).sum();
        let mut loss_sum = 0.0f64;
        let mut tokens = 0;
        for batch in micro_batches {
            let n = batch.num_tokens();
            if n == 0 {
                continue;
            }
            tokens += batch.inputs.len();
            let loss = self.model.loss(batch);
            loss_sum += loss.item() as f64 * n as f64;
            loss.mul_scalar(n as f32 / counted as f32).backward();
        }
        let params = self.optimizer.parameters();
        let norm = match self.cfg.grad_clip {
            Some(max) => clip_grad_norm(&params, max),
            None => grad_norm(&params),
        };
        // Non-finite gradients skip the update entirely (the loss-scale skip of
        // mixed-precision training, minus the scale): latent weights stay as they
        // were, the step counter still advances, and the offending norm is
        // reported in `StepStats::grad_norm` so the divergence is visible in logs
        // rather than silent.
        if norm.is_finite() {
            self.optimizer.step();
        } else {
            self.optimizer.set_steps(step + 1);
        }
        self.optimizer.zero_grad();
        let loss = if counted == 0 { 0.0 } else { (loss_sum / counted as f64) as f32 };
        StepStats { step: step + 1, loss, lr, grad_norm: norm, tokens, secs: t0.elapsed().as_secs_f64() }
    }

    /// Mean loss over up to `max_batches` batches from the start of `loader`.
    pub fn evaluate<D: Dataset>(&self, loader: &mut DataLoader<D>, max_batches: usize) -> EvalStats
    where
        Batch: Collate<D::Item, Output = Batch>,
    {
        let stats = evaluate(self.model, loader, max_batches, self.step());
        self.model.train();
        stats
    }

    fn emit_eval<D: Dataset>(&self, loader: Option<&mut DataLoader<D>>, on_event: &mut impl FnMut(TrainEvent<'_>))
    where
        Batch: Collate<D::Item, Output = Batch>,
    {
        if let Some(ev) = loader {
            on_event(TrainEvent::Eval(&self.evaluate(ev, self.cfg.eval_batches)));
        }
    }

    /// Train until `max_steps`, reporting progress through `on_event`.
    ///
    /// Fails if no parameter is trainable, and once [`MAX_NONFINITE_STEPS`]
    /// consecutive steps had non-finite gradients; the final save is then
    /// skipped, so the last periodic save of the run is kept as it was.
    pub fn fit<D: Dataset>(
        &mut self,
        train: &mut DataLoader<D>,
        mut eval: Option<&mut DataLoader<D>>,
        mut on_event: impl FnMut(TrainEvent<'_>),
    ) -> Result<()>
    where
        Batch: Collate<D::Item, Output = Batch>,
    {
        if !self.optimizer.parameters().iter().any(Tensor::requires_grad) {
            bail!(Config, "nothing to train: no parameter of the optimizer requires gradients");
        }
        let c = self.cfg.clone();
        let mut window: Vec<StepStats> = Vec::new();
        let mut nonfinite = 0;
        while self.step() < c.max_steps {
            let micro: Vec<Batch> = (0..c.grad_accum).filter_map(|_| train.next_batch::<Batch>()).collect();
            if micro.is_empty() {
                break;
            }
            let stats = self.train_step(&micro);
            nonfinite = if stats.grad_norm.is_finite() { 0 } else { nonfinite + 1 };
            let diverged = nonfinite >= MAX_NONFINITE_STEPS;
            let step = stats.step;
            window.push(stats);
            if every(c.log_every, step) || (c.log_every > 0 && (step == c.max_steps || diverged)) {
                on_event(TrainEvent::Log(&summarize(&window)));
                window.clear();
            }
            if diverged {
                bail!(
                    Config,
                    "training diverged: no finite gradient norm in {nonfinite} consecutive steps (up to step {step}); lower the learning rate"
                );
            }
            if every(c.eval_every, step) {
                self.emit_eval(eval.as_deref_mut(), &mut on_event);
            }
            if every(c.save_every, step) && step != c.max_steps {
                on_event(TrainEvent::Save { step, optimizer: self.optimizer.as_ref(), last: false, data: train.position() });
            }
        }
        if !every(c.eval_every, self.step()) {
            self.emit_eval(eval, &mut on_event);
        }
        on_event(TrainEvent::Save { step: self.step(), optimizer: self.optimizer.as_ref(), last: true, data: train.position() });
        Ok(())
    }
}

/// Whether a periodic action with period `n` (0 = never) fires at `step`.
fn every(n: u64, step: u64) -> bool {
    n > 0 && step.is_multiple_of(n)
}

/// Token-weighted mean loss of `model` over up to `max_batches` batches from
/// the start of `loader` (evaluation mode, no gradients): the mean over all
/// targets that count.
pub fn evaluate<M: LossModel, D: Dataset>(model: &M, loader: &mut DataLoader<D>, max_batches: usize, step: u64) -> EvalStats
where
    Batch: Collate<D::Item, Output = Batch>,
{
    let t0 = Instant::now();
    model.eval();
    loader.reset();
    let (mut sum, mut tokens) = (0.0f64, 0usize);
    no_grad(|| {
        for _ in 0..max_batches {
            let Some(batch) = loader.next_in_epoch::<Batch>() else { break };
            let n = batch.num_tokens();
            if n > 0 {
                sum += model.loss(&batch).item() as f64 * n as f64;
                tokens += n;
            }
        }
    });
    let loss = if tokens == 0 { f32::NAN } else { (sum / tokens as f64) as f32 };
    EvalStats { step, loss, tokens, secs: t0.elapsed().as_secs_f64() }
}

/// Average a logging window into one record.
fn summarize(window: &[StepStats]) -> StepStats {
    let n = window.len().max(1) as f32;
    let last = window.last().expect("non-empty window");
    StepStats {
        step: last.step,
        loss: window.iter().map(|s| s.loss).sum::<f32>() / n,
        lr: last.lr,
        grad_norm: window.iter().map(|s| s.grad_norm).sum::<f32>() / n,
        tokens: window.iter().map(|s| s.tokens).sum(),
        secs: window.iter().map(|s| s.secs).sum(),
    }
}

#[cfg(test)]
mod tests;

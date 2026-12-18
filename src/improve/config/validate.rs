//! Bounds of a run's settings. config.json is read from disk, so a size
//! too large to run, or a share written as a percentage, is refused before
//! anything is loaded or allocated.

use super::ImproveConfig;
use crate::models::TransformerConfig;
use crate::{Result, TritError};

impl ImproveConfig {
    /// Most task families of a run.
    pub const MAX_FAMILIES: usize = 64;
    /// Most tasks per family of a set, and per round.
    pub const MAX_TASKS: usize = 100_000;
    /// Most evaluation prompts per family the sets of every scheduled round
    /// take (gate + test + confirm × (rounds + 1), the fresh set included).
    pub const MAX_EVAL_PROMPTS: usize = 1_000_000;
    /// Most samples per task.
    pub const MAX_SAMPLES: usize = 1024;
    /// Most replies sampled by one phase: a round, the base model's
    /// evaluation, a final evaluation.
    pub const MAX_REPLIES: usize = 1 << 22;
    /// Most rounds of a run.
    pub const MAX_ROUNDS: usize = 1000;
    /// Most tokens of the guard text.
    pub const MAX_GUARD_TOKENS: usize = 1 << 24;
    /// Most anchor prompts of a run, built-in ones included (checked by
    /// [`AnchorSet::of`](crate::improve::AnchorSet::of) once they are read).
    /// At the bound, on Bonsai-1.7B and 4 vCPUs, init answers them in about
    /// 25 minutes and every gate measures its 40% in about 8 (measured on the
    /// 160 built-in ones, replies of 52 tokens on average).
    pub const MAX_ANCHORS: usize = 1024;

    /// Fails on settings a run cannot use.
    pub fn validate(&self) -> Result<()> {
        let (sets, s, families) = (&self.sets, &self.sampling, self.families.len());
        if families == 0 {
            return Err(TritError::config("no task family to improve"));
        }
        let names: Vec<&str> = self.families.iter().map(|f| f.split(':').next().unwrap_or_default().trim()).collect();
        if let Some(name) = names.iter().enumerate().find_map(|(i, n)| names[..i].contains(n).then_some(n)) {
            let msg = format!("families: {name} is named twice (join its levels with +, e.g. {name}:1+3)");
            return Err(TritError::config(msg));
        }
        let max_seq = TransformerConfig::MAX_SEQ_LEN;
        let eval = sets.confirm.saturating_mul(self.schedule.rounds + 1).saturating_add(sets.gate).saturating_add(sets.test);
        // A greedy reply and the samples of every task.
        let replies = |tasks: usize| tasks.saturating_mul(s.samples.saturating_add(1));
        let replies = replies(s.tasks).max(replies(sets.gate.max(sets.test)).saturating_mul(families));
        let c = &self.curriculum;
        let checks = [
            count("families", families, Self::MAX_FAMILIES),
            count("sets.gate", sets.gate, Self::MAX_TASKS),
            at_most("sets.test", sets.test, Self::MAX_TASKS),
            count("sets.confirm", sets.confirm, Self::MAX_TASKS),
            at_most("schedule.rounds", self.schedule.rounds, Self::MAX_ROUNDS),
            count("schedule.patience", self.schedule.patience, Self::MAX_ROUNDS),
            count("sampling.tasks", s.tasks, Self::MAX_TASKS),
            count("sampling.samples", s.samples, Self::MAX_SAMPLES),
            count("sampling.max_new_tokens", s.max_new_tokens, max_seq),
            count("select.per_task", self.select.per_task, Self::MAX_SAMPLES),
            count("guard.tokens", self.guard.tokens, Self::MAX_GUARD_TOKENS),
            count("guard.seq_len", self.guard.seq_len, max_seq),
            count("anchors.reply_tokens", self.anchors.reply_tokens, max_seq),
            share("anchors.guard_share", self.anchors.guard_share, 0.0, 1.0, false),
            ensure(eval <= Self::MAX_EVAL_PROMPTS, || {
                let max = Self::MAX_EVAL_PROMPTS;
                format!("the sets take {eval} evaluation prompts per family (gate + test + confirm x (rounds + 1)); at most {max}")
            }),
            ensure(replies <= Self::MAX_REPLIES, || {
                let max = Self::MAX_REPLIES;
                format!(
                    "a phase would sample {replies} replies (tasks x (samples + 1)); at most {max}: lower sampling.samples or the sizes"
                )
            }),
            ensure((0.0..1.0).contains(&self.replay.fraction), || "replay.fraction must be in [0, 1)".into()),
            ensure((0.0..1.0).contains(&self.replay.distil), || "replay.distil must be in [0, 1)".into()),
            share("curriculum.low", c.low, 0.0, 1.0, false),
            share("curriculum.high", c.high, 0.0, 1.0, false),
            ensure(c.low <= c.high, || "curriculum.low must not exceed curriculum.high".into()),
            share("curriculum.decay", c.decay, 0.0, 1.0, false),
            share("go.max_greedy", self.go.max_greedy, 0.0, 1.0, false),
            share("go.min_gap", self.go.min_gap, -1.0, 1.0, false),
        ];
        checks.into_iter().collect::<Result<Vec<()>>>()?;
        // Bad sampling settings are refused before a model is loaded.
        s.rollout(false, s.samples, self.seed).sampling.validate()?;
        self.gate.validate()?;
        self.train.validate()
    }
}

/// Fails unless `value` is from 1 to `max`.
pub(crate) fn count(name: &str, value: usize, max: usize) -> Result<()> {
    ensure((1..=max).contains(&value), || format!("{name} must be from 1 to {max}, not {value}"))
}

/// Fails unless `value` is at most `max`.
fn at_most(name: &str, value: usize, max: usize) -> Result<()> {
    ensure(value <= max, || format!("{name} must be at most {max}, not {value}"))
}

/// Fails unless `value` is in `[low, high]`, `(low, high]` with `open`.
pub(crate) fn share(name: &str, value: f64, low: f64, high: f64, open: bool) -> Result<()> {
    let ok = (if open { value > low } else { value >= low }) && value <= high;
    ensure(ok, || format!("{name} must be in {}{low}, {high}], not {value}", if open { "(" } else { "[" }))
}

/// Fails with `message` unless `ok`.
pub(crate) fn ensure(ok: bool, message: impl FnOnce() -> String) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(TritError::config(message()))
    }
}

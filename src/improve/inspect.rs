//! Looking into a run: replies its rounds were trained on, and evaluations
//! of an adapter against the base model, the sealed test set included.

use std::str::FromStr;
use std::time::Instant;

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

use super::ledger::{files, read_lines, RunDir};
use super::metrics::Metrics;
use super::paired::{bootstrap_delta, Paired};
use super::rollout::TaskRollouts;
use super::scorecard::Scorecard;
use super::sets::{Purpose, Split, TaskSets};
use super::trainer::SelfTrainer;
use crate::{bail, Result, TritError};

/// A task set to evaluate on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalSet {
    /// The gate set (biased upwards: every round was judged on it).
    Gate,
    /// A set of the confirm set's size that no gate used and no round
    /// trained on.
    Confirm,
    /// The sealed test set, with samples: the number to report.
    Final,
}

impl EvalSet {
    /// Name in commands and reports.
    pub fn name(self) -> &'static str {
        match self {
            Self::Gate => "gate",
            Self::Confirm => "confirm",
            Self::Final => "final",
        }
    }
}

impl FromStr for EvalSet {
    type Err = TritError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "gate" => Ok(Self::Gate),
            "confirm" => Ok(Self::Confirm),
            "final" => Ok(Self::Final),
            _ => bail!(Config, "unknown set '{s}' (gate, confirm or final)"),
        }
    }
}

/// An adapter against the base model on one set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SetEvaluation {
    /// [`EvalSet::name`].
    pub set: String,
    /// Round of the adapter.
    pub round: usize,
    /// Tasks of the set.
    pub tasks: usize,
    /// The base model's metrics.
    pub base: Metrics,
    /// The adapted model's metrics.
    pub adapted: Metrics,
    /// Greedy results, base against adapted, task by task.
    pub paired: Paired,
    /// 95% bootstrap interval of the greedy pass@1 difference.
    pub ci95: [f64; 2],
    /// The same per family, with several families.
    pub families: Vec<(String, Paired)>,
    /// Wall-clock time.
    pub secs: f64,
}

/// A reply a round was trained on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sample {
    /// The question asked.
    pub question: String,
    /// The verified reply.
    pub reply: String,
}

/// Up to `n` passed samples of `round`, chosen at random (the same each time).
pub fn passed_samples(dir: &RunDir, round: usize, n: usize) -> Result<Vec<Sample>> {
    let rollouts: Vec<TaskRollouts> = read_lines(&dir.round(round).file(files::ROLLOUTS))?;
    let mut passed: Vec<Sample> = rollouts
        .iter()
        .flat_map(|r| {
            r.samples.iter().filter(|s| s.verdict.passed).map(|s| Sample { question: r.task.question().into(), reply: s.text.clone() })
        })
        .collect();
    passed.shuffle(&mut StdRng::seed_from_u64(round as u64));
    passed.truncate(n);
    Ok(passed)
}

/// The round named `name`: `round-002`, `2`, or `best` (also when `None`).
pub fn parse_round(name: Option<&str>, best: Option<usize>) -> Result<usize> {
    let no_best = || TritError::config("no round was accepted yet: name one (e.g. round-001)");
    match name.map(str::trim) {
        None | Some("best") => best.ok_or_else(no_best),
        Some(n) => {
            let digits = n.strip_prefix("round-").unwrap_or(n);
            digits.parse().ok().filter(|&r| r > 0).ok_or_else(|| TritError::config(format!("not a round: '{n}' (e.g. round-002 or best)")))
        }
    }
}

impl SelfTrainer {
    /// Evaluate the adapter of `round` and the base model on `set`; the
    /// final evaluation is also written to `final.json` (for the best
    /// round) or `final-round-00k.json`.
    pub fn evaluate(&self, set: EvalSet, round: usize) -> Result<SetEvaluation> {
        let t0 = Instant::now();
        let _lock = self.dir().lock()?;
        let adapter = self.dir().round(round).file(files::ADAPTER);
        if !adapter.is_file() {
            bail!(Config, "round {round} has no adapter ({})", adapter.display());
        }
        self.base_eval()?;
        let cfg = self.config();
        let sets = TaskSets::new(self.policies().specs(), cfg.seed, &cfg.sets);
        let tasks = sets.split(match set {
            EvalSet::Gate => Split::Gate,
            EvalSet::Confirm => Split::Fresh,
            EvalSet::Final => Split::Test,
        })?;
        if tasks.is_empty() {
            bail!(Config, "the {} set is empty (see sets.test)", set.name());
        }
        let samples = if set == EvalSet::Final { cfg.sampling.samples } else { 0 };
        let rollout = cfg.sampling.rollout(true, samples, Purpose::FinalSamples.seed(cfg.seed));
        let answer = |adapter| -> Result<Vec<TaskRollouts>> {
            let model = self.policies().load(adapter)?;
            self.policies().answer(&model, &tasks, rollout.clone(), |_| Ok(()))
        };
        let (base, adapted) = (answer(None)?, answer(Some(&adapter))?);
        let (b, a) = (Scorecard::greedy(&base), Scorecard::greedy(&adapted));
        let paired = b.paired(&a)?;
        let (lo, hi) = bootstrap_delta(&b.passed(), &a.passed(), 2000, 0.95, cfg.seed);
        let names = b.families();
        let families = if names.len() > 1 {
            names.iter().map(|f| Ok((f.to_string(), b.family(f).paired(&a.family(f))?))).collect::<Result<_>>()?
        } else {
            Vec::new()
        };
        let report = SetEvaluation {
            set: set.name().into(),
            round,
            tasks: tasks.len(),
            base: Metrics::of(&base),
            adapted: Metrics::of(&adapted),
            paired,
            ci95: [lo, hi],
            families,
            secs: t0.elapsed().as_secs_f64(),
        };
        if set == EvalSet::Final {
            let best = self.ledger()?.best();
            let name = if best == Some(round) { files::FINAL.to_string() } else { format!("final-{}.json", RunDir::round_name(round)) };
            self.dir().write(&name, &report)?;
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_and_sets_parse() {
        assert_eq!(parse_round(Some("round-002"), Some(5)).unwrap(), 2);
        assert_eq!(parse_round(Some("3"), None).unwrap(), 3);
        assert_eq!(parse_round(None, Some(5)).unwrap(), 5);
        assert_eq!(parse_round(Some("best"), Some(1)).unwrap(), 1);
        assert!(parse_round(None, None).unwrap_err().to_string().contains("no round was accepted"));
        for bad in ["round-x", "0", "-1", "round-"] {
            assert!(parse_round(Some(bad), Some(1)).is_err(), "{bad}");
        }
        assert_eq!("final".parse::<EvalSet>().unwrap(), EvalSet::Final);
        assert_eq!(EvalSet::Confirm.name(), "confirm");
        assert!("test".parse::<EvalSet>().is_err());
    }
}

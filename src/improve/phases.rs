//! The phases of a round, each leaving a file behind: the plan, the
//! samples, the training examples, the adapter, and the verdicts of the
//! gate and of the confirm set.

use std::collections::HashSet;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::baseline::BaseEval;
use super::curriculum::{Curriculum, LevelQuota, LevelStats};
use super::gate::{Confirmation, Decision, Gate, GuardStats, Perplexities};
use super::learn::{train_adapter, TrainReport};
use super::ledger::{files, read_lines, Ledger, LineAppender, RoundDir};
use super::replay::ReplayBuffer;
use super::rollout::TaskRollouts;
use super::scorecard::Scorecard;
use super::seed::derive_seed;
use super::select::{Selector, TrainRecord};
use super::sets::{task_key, Purpose, TaskSets};
use super::task::{Task, TaskSpec};
use super::trainer::SelfTrainer;
use crate::io::{save_adapter, ExportOptions};
use crate::{bail, Result, TritError};

/// A round's tasks, fixed when it starts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoundPlan {
    /// Number of the round.
    pub round: usize,
    /// Round of the adapter that samples (none: the base model).
    pub incumbent: Option<usize>,
    /// Tasks per family and level.
    pub quotas: Vec<LevelQuota>,
    /// The tasks.
    pub tasks: Vec<Task>,
}

/// The candidate on the gate set: a round's `gate.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateReport {
    /// Greedy results task by task (the incumbent's if accepted).
    pub candidate: Scorecard,
    /// Perplexity of the guard text, if one is set.
    pub perplexity: Option<f64>,
    /// The verdict.
    pub decision: Decision,
    /// Wall-clock time.
    pub secs: f64,
}

/// Both policies on the confirm set: a round's `confirm.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConfirmReport {
    /// The incumbent's greedy results.
    pub incumbent: Scorecard,
    /// The candidate's greedy results.
    pub candidate: Scorecard,
    /// The verdict.
    pub confirmation: Confirmation,
    /// Wall-clock time.
    pub secs: f64,
}

impl SelfTrainer {
    /// The tasks of round `r`: levels from the curriculum, prompts outside
    /// the gate, test and confirm sets.
    pub(super) fn plan(&self, r: usize, ledger: &Ledger, base: &BaseEval) -> Result<RoundPlan> {
        let mut curriculum = Curriculum::new(self.cfg.curriculum.clone());
        curriculum.observe(&base.level_stats);
        for record in ledger.rounds() {
            curriculum.observe(&record.levels);
        }
        let (specs, cfg) = (self.policies.specs(), &self.cfg);
        let allowed: Vec<&TaskSpec> = specs.iter().filter(|s| base.allows(s.family.name(), &cfg.go)).collect();
        let quotas = curriculum.plan(&allowed, cfg.sampling.tasks);
        let sets = TaskSets::new(specs, cfg.seed);
        let evaluation = [
            sets.spread(Purpose::Gate, cfg.sets.gate),
            sets.spread(Purpose::Test, cfg.sets.test),
            sets.spread(Purpose::Confirm(r), cfg.sets.confirm),
        ];
        let exclude: HashSet<String> = evaluation.iter().flatten().map(task_key).collect();
        let tasks = sets.train(r, &quotas, &exclude)?;
        Ok(RoundPlan { round: r, incumbent: ledger.best(), quotas, tasks })
    }

    /// The incumbent's samples of the plan's tasks, continuing `rollouts.jsonl`.
    pub(super) fn sample(&mut self, rd: &RoundDir, plan: &RoundPlan) -> Result<Vec<TaskRollouts>> {
        let path = rd.file(files::ROLLOUTS);
        let mut done: Vec<TaskRollouts> = read_lines(&path)?;
        if done.len() > plan.tasks.len() || done.iter().zip(&plan.tasks).any(|(d, t)| d.task.id != t.id) {
            bail!(Config, "{} does not hold the samples of {}", path.display(), rd.file(files::PLAN).display());
        }
        let rest = &plan.tasks[done.len()..];
        if rest.is_empty() {
            return Ok(done);
        }
        if !done.is_empty() {
            self.say(&format!("  resuming after {} of {} tasks", done.len(), plan.tasks.len()));
        }
        let model = self.policies.load(self.adapter(plan.incumbent).as_deref())?;
        let s = &self.cfg.sampling;
        let cfg = s.rollout(false, s.samples, Purpose::Samples(plan.round).seed(self.cfg.seed));
        let mut out = LineAppender::open(&path)?;
        let (total, log) = (plan.tasks.len(), &mut self.log);
        let mut n = done.len();
        let fresh = self.policies.answer(&model, rest, cfg, |t| {
            out.push(t)?;
            n += 1;
            if n.is_multiple_of(25) || n == total {
                log(&format!("  samples: {n}/{total} tasks"));
            }
            Ok(())
        })?;
        done.extend(fresh);
        Ok(done)
    }

    /// The round's rewarded replies, then replayed ones of accepted rounds.
    pub(super) fn select(&self, r: usize, rollouts: &[TaskRollouts], ledger: &Ledger) -> Result<Vec<TrainRecord>> {
        let seed = Purpose::Choices(r).seed(self.cfg.seed);
        let selected = Selector::new(&self.cfg.select, seed).select(r, rollouts, |t| self.policies.prompt(t));
        // A prompt of another length than its samples': the samples are not this run's.
        let mut records = selected
            .map_err(|e| match e {
                TritError::Format(_) => e.at(&self.dir.round(r).file(files::ROLLOUTS)),
                e => e,
            })?
            .records;
        let mut buffer = ReplayBuffer::new(self.cfg.replay.clone());
        for past in ledger.rounds().iter().filter(|p| p.accepted) {
            buffer.add(read_lines::<TrainRecord>(&self.dir.round(past.round).file(files::TRAIN))?);
        }
        // Levels the incumbent now does worse on than when an example was sampled come first.
        let now = LevelStats::of(rollouts);
        let accuracy = |stats: &[LevelStats], t: &TrainRecord| {
            stats.iter().find(|s| s.family == t.family && s.level == t.level).map(LevelStats::accuracy)
        };
        let then = |t: &TrainRecord| ledger.rounds().iter().find(|p| p.round == t.round).and_then(|p| accuracy(&p.levels, t));
        let priority = |t: &TrainRecord| matches!((accuracy(&now, t), then(t)), (Some(a), Some(b)) if a < b);
        let replay = buffer.draw(buffer.quota(records.len()), priority, derive_seed(seed, &[1]));
        records.extend(replay);
        Ok(records)
    }

    /// Train round `r`'s adapter from the base model on `train`.
    pub(super) fn train(&mut self, r: usize, rd: &RoundDir, train: &[TrainRecord]) -> Result<TrainReport> {
        let seed = derive_seed(Purpose::Choices(r).seed(self.cfg.seed), &[2]);
        crate::manual_seed(seed);
        let model = self.policies.load_trainable(self.cfg.train.lora())?;
        // Training starts over after an interruption, and so does its log.
        let mut log = LineAppender::create(&rd.file(files::TRAIN_LOG))?;
        let examples = train.iter().map(TrainRecord::example).collect();
        let report = train_adapter(&model, examples, &self.cfg.train, seed, |line| {
            log.push(&line).ok();
        })?;
        self.say(&format!("  {} steps, loss {:.4} -> {:.4} in {:.0} s", report.steps, report.first_loss, report.last_loss, report.secs));
        save_adapter(rd.file(files::ADAPTER), &model, ExportOptions::DEFAULT_DENSE_DTYPE)?;
        rd.write(files::TRAIN_REPORT, &report)?;
        Ok(report)
    }

    /// The candidate's greedy results on the gate set, its perplexity, and the verdict.
    pub(super) fn gate(&self, rd: &RoundDir, plan: &RoundPlan, base: &BaseEval) -> Result<GateReport> {
        let t0 = Instant::now();
        let tasks = TaskSets::new(self.policies.specs(), self.cfg.seed).spread(Purpose::Gate, self.cfg.sets.gate);
        let best = match plan.incumbent {
            Some(b) => self.dir.round(b).read::<GateReport>(files::GATE)?.candidate,
            None => base.gate.clone(),
        };
        let model = self.policies.load(Some(&rd.file(files::ADAPTER)))?;
        let candidate = self.policies.scorecard(&model, &tasks, self.cfg.sampling.max_new_tokens)?;
        let perplexity = self.policies.perplexity(&model);
        let pair = base.perplexity.zip(perplexity).map(|(base, candidate)| Perplexities { base, candidate });
        let guards = GuardStats { base_mean_tokens: base.gate.mean_tokens(), perplexity: pair };
        let decision = Gate::new(self.cfg.gate.clone()).decide(&best, &candidate, &guards)?;
        let report = GateReport { candidate, perplexity, decision, secs: t0.elapsed().as_secs_f64() };
        rd.write(files::GATE, &report)?;
        Ok(report)
    }

    /// Incumbent and candidate on round `r`'s fresh confirm set.
    pub(super) fn confirm(&self, r: usize, rd: &RoundDir, plan: &RoundPlan) -> Result<ConfirmReport> {
        let t0 = Instant::now();
        let tasks = TaskSets::new(self.policies.specs(), self.cfg.seed).spread(Purpose::Confirm(r), self.cfg.sets.confirm);
        let max_new = self.cfg.sampling.max_new_tokens;
        let incumbent = self.policies.scorecard(&self.policies.load(self.adapter(plan.incumbent).as_deref())?, &tasks, max_new)?;
        let candidate = self.policies.scorecard(&self.policies.load(Some(&rd.file(files::ADAPTER)))?, &tasks, max_new)?;
        let confirmation = Gate::new(self.cfg.gate.clone()).confirm(&incumbent, &candidate)?;
        let report = ConfirmReport { incumbent, candidate, confirmation, secs: t0.elapsed().as_secs_f64() };
        rd.write(files::CONFIRM, &report)?;
        Ok(report)
    }
}

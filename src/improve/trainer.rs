//! The self-improvement loop: verified expert iteration, round by round.
//!
//! A round samples `K` replies to fresh tasks with the incumbent policy,
//! keeps the verified ones, trains a fresh LoRA adapter on them (plus some
//! replayed from accepted rounds) on the frozen base model, and lets the
//! [`Gate`] decide whether it replaces the incumbent. Every phase leaves a
//! file behind, so a run killed at any point resumes where it stopped.

use std::collections::HashSet;
use std::path::PathBuf;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::baseline::BaseEval;
use super::config::ImproveConfig;
use super::curriculum::{Curriculum, LevelQuota, LevelStats};
use super::gate::{Confirmation, Decision, Gate, GuardStats, Perplexities};
use super::learn::{train_adapter, TrainReport};
use super::ledger::{files, read_lines, write_lines, Ledger, LineAppender, RoundDir, RoundRecord, RunDir};
use super::metrics::ReplyStats;
use super::policy::Policies;
use super::replay::ReplayBuffer;
use super::rollout::TaskRollouts;
use super::scorecard::Scorecard;
use super::seed::derive_seed;
use super::select::{Selector, TrainRecord};
use super::sets::{task_key, Purpose, TaskSets};
use super::task::{level_label, Task, TaskSpec};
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

/// What a call of [`SelfTrainer::run`] did.
#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    /// The rounds finished by the call.
    pub rounds: Vec<RoundRecord>,
    /// The round of the incumbent adapter (none: the base model).
    pub best: Option<usize>,
    /// Why the run stopped.
    pub stopped: String,
}

/// Where a [`SelfTrainer`] reports progress, a line at a time.
type Log = dyn FnMut(&str) + Send + Sync;

/// Runs the self-improvement loop of a run directory.
pub struct SelfTrainer {
    dir: RunDir,
    cfg: ImproveConfig,
    /// Settings changed by [`SelfTrainer::configure`] and not saved yet.
    unsaved: Vec<String>,
    policies: Policies,
    log: Box<Log>,
}

impl SelfTrainer {
    /// Start a run in `dir`, which must not hold one: write `config.json`
    /// and evaluate the base model (`base_eval.json`), reporting progress
    /// through `log` (as later calls do).
    pub fn init(dir: impl Into<PathBuf>, cfg: ImproveConfig, log: impl FnMut(&str) + Send + Sync + 'static) -> Result<Self> {
        let specs = cfg.specs()?;
        Self::init_with(dir, cfg, specs, log)
    }

    /// [`SelfTrainer::init`] with families of `specs` (e.g. custom ones);
    /// `cfg.families` only names them.
    pub fn init_with(
        dir: impl Into<PathBuf>,
        cfg: ImproveConfig,
        specs: Vec<TaskSpec>,
        log: impl FnMut(&str) + Send + Sync + 'static,
    ) -> Result<Self> {
        let dir = RunDir::new(dir);
        if dir.file(files::CONFIG).exists() {
            bail!(Config, "{} already holds a run (see `trit improve run`)", dir.root().display());
        }
        cfg.validate()?;
        std::fs::create_dir_all(dir.root()).map_err(|e| TritError::io_at(dir.root(), e))?;
        let mut this = Self::build(dir, cfg, specs)?.with_log(log);
        let total = this.cfg.sets.gate * this.policies.specs().len();
        this.say(&format!("evaluating the base model on {total} gate tasks"));
        let log = &mut this.log;
        let base = BaseEval::measure(&this.policies, &this.cfg, |done, n| {
            if done.is_multiple_of(50) || done == n {
                log(&format!("  base: {done}/{n} tasks"));
            }
        })?;
        this.dir.write(files::BASE_EVAL, &base)?;
        // Written last: a run exists once its base model is evaluated.
        this.cfg.save(this.dir.file(files::CONFIG))?;
        Ok(this)
    }

    /// Open the run in `dir`.
    pub fn open(dir: impl Into<PathBuf>) -> Result<Self> {
        let dir = RunDir::new(dir);
        let cfg = ImproveConfig::load(dir.file(files::CONFIG))?;
        let specs = cfg.specs()?;
        Self::build(dir, cfg, specs)
    }

    /// [`SelfTrainer::open`] with families of `specs`.
    pub fn open_with(dir: impl Into<PathBuf>, specs: Vec<TaskSpec>) -> Result<Self> {
        let dir = RunDir::new(dir);
        let cfg = ImproveConfig::load(dir.file(files::CONFIG))?;
        Self::build(dir, cfg, specs)
    }

    fn build(dir: RunDir, cfg: ImproveConfig, specs: Vec<TaskSpec>) -> Result<Self> {
        let policies = Policies::new(&cfg, specs)?;
        Ok(Self { dir, cfg, unsaved: Vec::new(), policies, log: Box::new(|_| {}) })
    }

    /// Report progress through `log`, a line at a time.
    pub fn with_log(mut self, log: impl FnMut(&str) + Send + Sync + 'static) -> Self {
        self.log = Box::new(log);
        self
    }

    /// The settings.
    pub fn config(&self) -> &ImproveConfig {
        &self.cfg
    }

    /// The run directory.
    pub fn dir(&self) -> &RunDir {
        &self.dir
    }

    /// The policies of the run.
    pub fn policies(&self) -> &Policies {
        &self.policies
    }

    /// The base model's evaluation.
    pub fn base_eval(&self) -> Result<BaseEval> {
        self.dir.read(files::BASE_EVAL)
    }

    /// The finished rounds.
    pub fn ledger(&self) -> Result<Ledger> {
        Ledger::open(self.dir.clone())
    }

    /// Change settings (`key=value`, see [`ImproveConfig::apply`]) for this
    /// and later runs. [`SelfTrainer::run`] saves them once the run starts,
    /// so that a run that refuses to leaves them as they were.
    pub fn configure(&mut self, assignments: &[String]) -> Result<Vec<String>> {
        let keys = self.cfg.apply(assignments, false)?;
        for key in &keys {
            if !self.unsaved.contains(key) {
                self.unsaved.push(key.clone());
            }
        }
        Ok(keys)
    }

    /// Run rounds until [`Schedule::rounds`](super::config::Schedule) are
    /// done or [`Schedule::patience`](super::config::Schedule) rounds in a
    /// row were rejected. A round interrupted earlier is continued only
    /// with `resume`. Settings [`SelfTrainer::configure`] changed are saved
    /// once the run starts.
    pub fn run(&mut self, resume: bool) -> Result<Summary> {
        let mut ledger = self.ledger()?;
        ledger.sync_best()?;
        let base = self.base_eval()?;
        if !self.policies.specs().iter().any(|s| base.allows(s.family.name(), &self.cfg.go)) {
            bail!(Config, "no family qualifies for improvement on the base model (see base_eval.json, or set go.enforce=false)");
        }
        let mut next = self.next_round(&ledger, resume)?;
        self.save_settings()?;
        let mut rounds = Vec::new();
        let stopped = loop {
            let r = match next {
                Ok(r) => r,
                Err(stopped) => break stopped,
            };
            let record = self.round(r, &ledger, &base)?;
            let verdict = if record.accepted { "accepted".to_string() } else { format!("rejected: {}", record.reasons.join("; ")) };
            self.say(&format!("round {r} {verdict}"));
            ledger.append(record.clone())?;
            rounds.push(record);
            next = self.next_round(&ledger, resume)?;
        };
        Ok(Summary { rounds, best: ledger.best(), stopped })
    }

    /// The round to run next, or why the run stops; fails for a round left
    /// unfinished unless `resume`.
    fn next_round(&self, ledger: &Ledger, resume: bool) -> Result<std::result::Result<usize, String>> {
        let r = ledger.next_round();
        if r > self.cfg.schedule.rounds {
            return Ok(Err(format!("{} done", rounds_text(self.cfg.schedule.rounds))));
        }
        if ledger.rejections_in_a_row() >= self.cfg.schedule.patience {
            return Ok(Err(format!("{} in a row rejected", rounds_text(ledger.rejections_in_a_row()))));
        }
        let rd = self.dir.round(r);
        if rd.path().exists() && !resume {
            bail!(Config, "round {r} was interrupted: pass --resume to continue it, or remove {} to start it over", rd.path().display());
        }
        Ok(Ok(r))
    }

    /// Save the settings changed since the run was opened, if any.
    fn save_settings(&mut self) -> Result<()> {
        if self.unsaved.is_empty() {
            return Ok(());
        }
        self.cfg.save(self.dir.file(files::CONFIG))?;
        let keys = std::mem::take(&mut self.unsaved);
        self.say(&format!("settings saved in config.json: {}", keys.join(", ")));
        Ok(())
    }

    /// Run (or continue) round `r`, phase by phase.
    fn round(&mut self, r: usize, ledger: &Ledger, base: &BaseEval) -> Result<RoundRecord> {
        let t0 = Instant::now();
        let rd = self.dir.round(r);
        let plan = match rd.has(files::PLAN) {
            true => rd.read(files::PLAN)?,
            false => {
                let plan = self.plan(r, ledger, base)?;
                rd.write(files::PLAN, &plan)?;
                plan
            }
        };
        let specs = self.policies.specs();
        let quotas: Vec<String> = plan.quotas.iter().map(|q| format!("{} x{}", level_label(specs, &q.family, q.level), q.tasks)).collect();
        self.say(&format!("round {r}: sampling {} with {}", quotas.join(", "), self.policy_name(plan.incumbent)));
        let rollouts = self.sample(&rd, &plan)?;
        let train = match rd.has(files::TRAIN) {
            true => read_lines(&rd.file(files::TRAIN))?,
            false => {
                let train = self.select(r, &rollouts, ledger)?;
                write_lines(&rd.file(files::TRAIN), &train)?;
                train
            }
        };
        let replayed = train.iter().filter(|t| t.replay).count();
        let mut record = RoundRecord {
            round: r,
            incumbent: plan.incumbent,
            levels: LevelStats::of(&rollouts),
            samples: ReplyStats::of(rollouts.iter().flat_map(|t| &t.samples)),
            examples: train.len() - replayed,
            replayed,
            train: None,
            gate: None,
            perplexity: None,
            confirm: None,
            accepted: false,
            reasons: Vec::new(),
            secs: 0.0,
        };
        if record.examples == 0 {
            record.reasons.push("no rewarded sample to train on".into());
            record.secs = t0.elapsed().as_secs_f64();
            return Ok(record);
        }
        self.say(&format!("round {r}: training on {} examples ({replayed} replayed)", train.len()));
        record.train = Some(match rd.has(files::TRAIN_REPORT) && rd.has(files::ADAPTER) {
            true => rd.read(files::TRAIN_REPORT)?,
            false => self.train(r, &rd, &train)?,
        });
        self.say(&format!("round {r}: gate"));
        let gate: GateReport = match rd.has(files::GATE) {
            true => rd.read(files::GATE)?,
            false => self.gate(&rd, &plan, base)?,
        };
        record.reasons = gate.decision.reasons();
        record.perplexity = gate.perplexity;
        let passed = gate.decision.accept;
        record.gate = Some(gate.decision);
        if passed && self.cfg.gate.confirm {
            self.say(&format!("round {r}: confirm"));
            let confirm: ConfirmReport = match rd.has(files::CONFIRM) {
                true => rd.read(files::CONFIRM)?,
                false => self.confirm(r, &rd, &plan)?,
            };
            let c = &confirm.confirmation.paired;
            if !confirm.confirmation.accept {
                record.reasons.push(format!("confirm: {:+.1} pp ({} gained / {} lost)", 100.0 * c.delta, c.n01, c.n10));
            }
            record.confirm = Some(confirm.confirmation);
        }
        record.accepted = record.reasons.is_empty();
        record.secs = t0.elapsed().as_secs_f64();
        Ok(record)
    }

    /// The tasks of round `r`: levels from the curriculum, prompts outside
    /// the gate, test and confirm sets.
    fn plan(&self, r: usize, ledger: &Ledger, base: &BaseEval) -> Result<RoundPlan> {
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
    fn sample(&mut self, rd: &RoundDir, plan: &RoundPlan) -> Result<Vec<TaskRollouts>> {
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
    fn select(&self, r: usize, rollouts: &[TaskRollouts], ledger: &Ledger) -> Result<Vec<TrainRecord>> {
        let seed = Purpose::Choices(r).seed(self.cfg.seed);
        let mut records = Selector::new(&self.cfg.select, seed).select(r, rollouts, |t| self.policies.prompt(t))?.records;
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
    fn train(&mut self, r: usize, rd: &RoundDir, train: &[TrainRecord]) -> Result<TrainReport> {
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
    fn gate(&self, rd: &RoundDir, plan: &RoundPlan, base: &BaseEval) -> Result<GateReport> {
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
    fn confirm(&self, r: usize, rd: &RoundDir, plan: &RoundPlan) -> Result<ConfirmReport> {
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

    /// The adapter of `round` (none: the base model).
    pub fn adapter(&self, round: Option<usize>) -> Option<PathBuf> {
        round.map(|r| self.dir.round(r).file(files::ADAPTER))
    }

    fn policy_name(&self, round: Option<usize>) -> String {
        round.map_or("the base model".into(), |r| format!("the adapter of round {r}"))
    }

    fn say(&mut self, line: &str) {
        (self.log)(line);
    }
}

/// `1 round`, `2 rounds`.
fn rounds_text(n: usize) -> String {
    format!("{n} round{}", if n == 1 { "" } else { "s" })
}

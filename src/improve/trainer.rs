//! The self-improvement loop: verified expert iteration, round by round.
//!
//! A round samples `K` replies to fresh tasks with the incumbent policy,
//! keeps the verified ones, trains a fresh LoRA adapter on them (plus some
//! replayed from accepted rounds) on the frozen base model, and lets the
//! [`Gate`](super::Gate) decide whether it replaces the incumbent. Every
//! phase leaves a file behind (see [`phases`](super::phases)), so a run
//! killed at any point resumes where it stopped.

use std::path::{Path, PathBuf};
use std::time::Instant;

use super::baseline::BaseEval;
use super::config::ImproveConfig;
use super::curriculum::LevelStats;
use super::learn::TrainReport;
use super::ledger::{files, read_lines, write_lines, Ledger, RoundRecord, RunDir};
use super::lock::RunActivity;
use super::metrics::ReplyStats;
use super::phases::{ConfirmReport, GateReport};
use super::policy::Policies;
use super::sets::TaskSets;
use super::task::{level_label, TaskSpec};
use super::throughput::progress_line;
use crate::{bail, Result, TritError};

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
    pub(super) dir: RunDir,
    pub(super) cfg: ImproveConfig,
    /// Settings changed by [`SelfTrainer::configure`] and not saved yet.
    unsaved: Vec<String>,
    pub(super) policies: Policies,
    pub(super) log: Box<Log>,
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
        dir.check_empty()?;
        cfg.validate()?;
        // Its files are found from any directory later.
        let cwd = std::env::current_dir().map_err(|e| TritError::io_at(Path::new("."), e))?;
        let cfg = cfg.rooted(&cwd);
        TaskSets::new(&specs, cfg.seed, &cfg.sets).check(cfg.schedule.rounds)?;
        std::fs::create_dir_all(dir.root()).map_err(|e| TritError::io_at(dir.root(), e))?;
        let lock = dir.lock(RunActivity::Init)?;
        // Another init may have started in the meantime.
        dir.check_empty()?;
        let mut this = Self::build(dir, cfg, specs)?.with_log(log);
        let model = this.policies.load(None)?;
        let total = this.cfg.sets.gate * this.policies.specs().len();
        this.say(&format!("evaluating the base model on {total} gate tasks"));
        let log = &mut this.log;
        let base = BaseEval::measure(&this.policies, &model, &this.cfg, |done, n, throughput| {
            if let Some(line) = progress_line("base", "tasks", done, n, 50, throughput) {
                log(&line);
            }
        })?;
        this.dir.write(files::BASE_EVAL, &base)?;
        // Written last: a run exists once its base model is evaluated.
        this.cfg.save(this.dir.file(files::CONFIG))?;
        drop(lock);
        Ok(this)
    }

    /// Open the run in `dir`.
    pub fn open(dir: impl Into<PathBuf>) -> Result<Self> {
        let dir = RunDir::new(dir);
        let cfg = ImproveConfig::load(dir.file(files::CONFIG))?;
        let specs = cfg.specs()?;
        Self::build(dir, cfg, specs)
    }

    /// [`SelfTrainer::open`] with settings changed (see
    /// [`SelfTrainer::configure`]), which are checked, with the sets they
    /// ask for, before the model is loaded.
    pub fn open_configured(dir: impl Into<PathBuf>, assignments: &[String]) -> Result<Self> {
        let dir = RunDir::new(dir);
        let mut cfg = ImproveConfig::load(dir.file(files::CONFIG))?;
        let keys = cfg.apply(assignments, false)?;
        let specs = cfg.specs()?;
        TaskSets::new(&specs, cfg.seed, &cfg.sets).check(cfg.schedule.rounds)?;
        let mut this = Self::build(dir, cfg, specs)?;
        this.unsaved_too(keys);
        Ok(this)
    }

    /// [`SelfTrainer::open`] with families of `specs`.
    pub fn open_with(dir: impl Into<PathBuf>, specs: Vec<TaskSpec>) -> Result<Self> {
        let dir = RunDir::new(dir);
        let cfg = ImproveConfig::load(dir.file(files::CONFIG))?;
        Self::build(dir, cfg, specs)
    }

    fn build(dir: RunDir, cfg: ImproveConfig, specs: Vec<TaskSpec>) -> Result<Self> {
        // Paths of a config.json written by hand are relative to the run.
        let policies = Policies::new(&cfg.rooted(dir.root()), specs)?;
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

    /// The base model's evaluation; fails unless the run's model and
    /// guard text are those it measured.
    pub fn base_eval(&self) -> Result<BaseEval> {
        let base: BaseEval = self.dir.read(files::BASE_EVAL)?;
        base.check(&self.policies, &self.cfg, &self.dir.file(files::BASE_EVAL))?;
        Ok(base)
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
        self.unsaved_too(keys.clone());
        Ok(keys)
    }

    /// Count `keys` among the settings to save.
    fn unsaved_too(&mut self, keys: Vec<String>) {
        for key in keys {
            if !self.unsaved.contains(&key) {
                self.unsaved.push(key);
            }
        }
    }

    /// Run rounds until [`Schedule::rounds`](super::config::Schedule) are
    /// done or [`Schedule::patience`](super::config::Schedule) rounds in a
    /// row were rejected. A round interrupted earlier is continued only
    /// with `resume`. Settings [`SelfTrainer::configure`] changed are saved
    /// once the run starts.
    pub fn run(&mut self, resume: bool) -> Result<Summary> {
        let _lock = self.dir.lock(RunActivity::Run)?;
        let mut ledger = self.ledger()?;
        ledger.sync_best()?;
        let base = self.base_eval()?;
        if self.cfg.guard.path.is_some() && base.perplexity.is_none() {
            bail!(Format, "{}: no perplexity of the guard text", self.dir.file(files::BASE_EVAL).display());
        }
        TaskSets::new(self.policies.specs(), self.cfg.seed, &self.cfg.sets).check(self.cfg.schedule.rounds)?;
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
            true => self.planned(r, &rd)?,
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
                let train = self.select(&plan, &rollouts, ledger)?;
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
        // Training is done once its report is written, with an adapter unless it diverged.
        let trained = match rd.has(files::TRAIN_REPORT) {
            true => Some(rd.read::<TrainReport>(files::TRAIN_REPORT)?).filter(|t| t.diverged.is_some() || rd.has(files::ADAPTER)),
            false => None,
        };
        let trained = match trained {
            Some(t) => t,
            None => self.train(&plan, &rd, &train)?,
        };
        let diverged = trained.diverged.clone();
        record.train = Some(trained);
        if let Some(why) = diverged {
            record.reasons.push(format!("training diverged: {why} (lower train.lr)"));
            record.secs = t0.elapsed().as_secs_f64();
            return Ok(record);
        }
        self.say(&format!("round {r}: gate"));
        let gate: GateReport = match rd.has(files::GATE) {
            true => rd.read(files::GATE)?,
            false => self.gate(&rd, &plan, base)?,
        };
        record.reasons = gate.decision.reasons();
        record.perplexity = gate.perplexity;
        let passed = gate.decision.accept;
        record.gate = Some(gate.decision);
        if passed && plan.settings.gate.confirm {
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

    /// The adapter of `round` (none: the base model).
    pub fn adapter(&self, round: Option<usize>) -> Option<PathBuf> {
        round.map(|r| self.dir.round(r).file(files::ADAPTER))
    }

    pub(super) fn policy_name(&self, round: Option<usize>) -> String {
        round.map_or("the base model".into(), |r| format!("the adapter of round {r}"))
    }

    pub(super) fn say(&mut self, line: &str) {
        (self.log)(line);
    }
}

/// `1 round`, `2 rounds`.
fn rounds_text(n: usize) -> String {
    format!("{n} round{}", if n == 1 { "" } else { "s" })
}

//! The phases of a round, each leaving a file behind: the plan, the
//! samples, the training examples, the adapter, and the verdicts of the
//! gate and of the confirm set.

use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::anchors::{AnchorStats, Anchors};
use super::baseline::BaseEval;
use super::config::{ImproveConfig, RoundSampling};
use super::curriculum::{Curriculum, LevelQuota, LevelStats};
use super::gate::{Confirmation, Decision, Gate, GateConfig};
use super::guards::{GuardStats, Perplexities};
use super::learn::{check_adapter_memory, train_adapter, AdapterTraining, TrainReport};
use super::ledger::{files, read_lines, require_lines, Ledger, LineAppender, RoundDir};
use super::replay::{mix_quota, ReplayBuffer, ReplayConfig};
use super::rollout::TaskRollouts;
use super::scorecard::Scorecard;
use super::seed::derive_seed;
use super::select::{SelectConfig, Selector, TrainRecord};
use super::sets::{Purpose, Split, TaskSets};
use super::task::{level_label, Task, TaskSpec};
use super::throughput::progress_line;
use super::trainer::SelfTrainer;
use crate::io::{save_adapter, ExportOptions};
use crate::memory::MemoryBudget;
use crate::nn::LoraConfig;
use crate::{bail, Result, TritError};

/// A round's tasks and settings, fixed when it starts: a round continued
/// after an interruption runs with them, whatever the run's settings are
/// by then.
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
    /// The settings of its phases.
    pub settings: RoundSettings,
}

/// The settings a round's phases read (sections of [`ImproveConfig`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoundSettings {
    /// How the incumbent samples.
    pub sampling: RoundSampling,
    /// Which replies it trains on.
    pub select: SelectConfig,
    /// How many earlier ones it replays.
    pub replay: ReplayConfig,
    /// How it trains its adapter.
    pub train: AdapterTraining,
    /// How the adapter is judged.
    pub gate: GateConfig,
}

impl RoundSettings {
    /// The settings of `cfg`.
    pub fn of(cfg: &ImproveConfig) -> Self {
        let cfg = cfg.clone();
        Self { sampling: cfg.sampling, select: cfg.select, replay: cfg.replay, train: cfg.train, gate: cfg.gate }
    }
}

impl RoundPlan {
    /// Fails unless it is a plan of round `r` that the run of `cfg` can
    /// continue (it was read from a file).
    fn check(&self, r: usize, cfg: &ImproveConfig) -> Result<()> {
        let s = &self.settings;
        if self.round != r {
            bail!(Format, "it plans round {}, not round {r}", self.round);
        }
        if s.sampling.max_new_tokens != cfg.sampling.max_new_tokens {
            bail!(Format, "its reply budget ({}) is not the run's ({})", s.sampling.max_new_tokens, cfg.sampling.max_new_tokens);
        }
        let s = s.clone();
        ImproveConfig { sampling: s.sampling, select: s.select, replay: s.replay, train: s.train, gate: s.gate, ..cfg.clone() }.validate()
    }
}

/// The candidate on the gate set: a round's `gate.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateReport {
    /// Greedy results task by task (the incumbent's if accepted).
    pub candidate: Scorecard,
    /// Perplexity of the guard text, if one is set and it is finite (the
    /// decision's perplexity check fails when it is not).
    pub perplexity: Option<f64>,
    /// The candidate against the base model on the guard anchors, if there
    /// are any and every number is finite (the decision's kl and entropy
    /// checks fail when one is not).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchors: Option<AnchorStats>,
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
    /// The tasks of round `r`: levels from the curriculum, prompts kept
    /// for training.
    pub(super) fn plan(&mut self, r: usize, ledger: &Ledger, base: &BaseEval) -> Result<RoundPlan> {
        let mut curriculum = Curriculum::new(self.cfg.curriculum.clone());
        curriculum.observe(&base.level_stats);
        for record in ledger.rounds() {
            curriculum.observe(&record.levels);
        }
        let (specs, cfg) = (self.policies.specs(), &self.cfg);
        let allowed: Vec<&TaskSpec> = specs.iter().filter(|s| base.allows(s.family.name(), &cfg.go)).collect();
        let planned = curriculum.plan(&allowed, cfg.sampling.tasks);
        let tasks = TaskSets::new(specs, cfg.seed, &cfg.sets).train(r, &planned)?;
        let mut quotas = Vec::new();
        let mut short = Vec::new();
        for q in planned {
            let n = tasks.iter().filter(|t| t.family == q.family && t.level == q.level).count();
            if n < q.tasks {
                short.push(format!("{} has {n} prompts to train on, not {}", level_label(specs, &q.family, q.level), q.tasks));
            }
            quotas.extend((n > 0).then_some(LevelQuota { tasks: n, ..q }));
        }
        let settings = RoundSettings::of(cfg);
        if tasks.is_empty() {
            bail!(Config, "round {r}: no prompt to train on ({})", short.join("; "));
        }
        for line in short {
            self.say(&format!("round {r}: {line}"));
        }
        Ok(RoundPlan { round: r, incumbent: ledger.best(), quotas, tasks, settings })
    }

    /// The plan round `r` was started with.
    pub(super) fn planned(&mut self, r: usize, rd: &RoundDir) -> Result<RoundPlan> {
        let plan: RoundPlan = rd.read(files::PLAN)?;
        plan.check(r, &self.cfg).map_err(|e| e.at(&rd.file(files::PLAN)))?;
        if plan.settings != RoundSettings::of(&self.cfg) {
            self.say(&format!(
                "round {r}: continued with the settings it started with ({}); the new ones apply from round {}, or to this one \
                 once {} is removed",
                rd.file(files::PLAN).display(),
                r + 1,
                rd.path().display()
            ));
        }
        Ok(plan)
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
        let s = &plan.settings.sampling;
        let cfg = s.rollout(false, s.samples, Purpose::Samples(plan.round).seed(self.cfg.seed));
        let mut out = LineAppender::open(&path)?;
        let (total, log) = (plan.tasks.len(), &mut self.log);
        let mut n = done.len();
        let fresh = self.policies.answer(&model, rest, cfg, |t, throughput| {
            out.push(t)?;
            n += 1;
            if let Some(line) = progress_line("samples", "tasks", n, total, 25, throughput) {
                log(&line);
            }
            Ok(())
        })?;
        done.extend(fresh);
        Ok(done)
    }

    /// The round's rewarded replies, then replayed ones of accepted rounds,
    /// then the base model's replies to some distil `anchors`.
    pub(super) fn select(
        &self,
        plan: &RoundPlan,
        rollouts: &[TaskRollouts],
        ledger: &Ledger,
        anchors: Option<&Anchors>,
    ) -> Result<Vec<TrainRecord>> {
        let (r, settings) = (plan.round, &plan.settings);
        let seed = Purpose::Choices(r).seed(self.cfg.seed);
        let selected = Selector::new(&settings.select, seed).select(r, rollouts, |t| self.policies.prompt(t));
        // A prompt of another length than its samples': the samples are not this run's.
        let mut records = selected
            .map_err(|e| match e {
                TritError::Format(_) => e.at(&self.dir.round(r).file(files::ROLLOUTS)),
                e => e,
            })?
            .records;
        let mut buffer = ReplayBuffer::new(settings.replay.clone());
        for past in ledger.rounds().iter().filter(|p| p.accepted) {
            // An accepted round's examples are replayed: they must be there.
            buffer.add(require_lines::<TrainRecord>(&self.dir.round(past.round).file(files::TRAIN))?);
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
        if let Some(anchors) = anchors {
            let distilled = anchors.records(r, mix_quota(records.len(), settings.replay.distil), derive_seed(seed, &[3]));
            records.extend(distilled);
        }
        Ok(records)
    }

    /// Train the round's adapter from the base model on `train`.
    pub(super) fn train(&mut self, plan: &RoundPlan, rd: &RoundDir, train: &[TrainRecord]) -> Result<TrainReport> {
        let settings = &plan.settings.train;
        let (anchors, examples): (Vec<&TrainRecord>, Vec<&TrainRecord>) = train.iter().partition(|t| t.anchor);
        let [examples, anchors] = [examples, anchors].map(|records| records.into_iter().map(TrainRecord::example).collect::<Vec<_>>());
        let lora = settings.lora();
        // Checked on adapters of rank 1, before those of the round's rank are allocated.
        let one = self.policies.load_trainable(LoraConfig { rank: 1, ..lora.clone() })?;
        check_adapter_memory(&one, lora.rank, examples.iter().chain(&anchors), settings, &MemoryBudget::detect())?;
        drop(one);
        let seed = derive_seed(Purpose::Choices(plan.round).seed(self.cfg.seed), &[2]);
        crate::manual_seed(seed);
        let model = self.policies.load_trainable(lora)?;
        // Training starts over after an interruption, and so does its log.
        let mut log = LineAppender::create(&rd.file(files::TRAIN_LOG))?;
        let report = train_adapter(&model, examples, anchors, settings, seed, |line| {
            log.push(&line).ok();
        })?;
        let loss = |l: Option<f32>| l.map_or("not finite".into(), |l| format!("{l:.4}"));
        self.say(&format!(
            "  {} steps, loss {} -> {} in {:.0} s",
            report.steps,
            loss(report.first_loss),
            loss(report.last_loss),
            report.secs
        ));
        let adapter = rd.file(files::ADAPTER);
        match report.diverged {
            None => {
                save_adapter(&adapter, &model, ExportOptions::DEFAULT_DENSE_DTYPE)?;
            }
            // A diverged round has no adapter, not even one of an earlier attempt.
            Some(_) => match std::fs::remove_file(&adapter) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(TritError::io_at(&adapter, e)),
                _ => {}
            },
        }
        rd.write(files::TRAIN_REPORT, &report)?;
        Ok(report)
    }

    /// The candidate's greedy results on the gate set, its perplexity, its
    /// divergence from the base model on the guard `anchors`, and the verdict.
    pub(super) fn gate(&mut self, rd: &RoundDir, plan: &RoundPlan, base: &BaseEval, anchors: Option<&Anchors>) -> Result<GateReport> {
        let t0 = Instant::now();
        let tasks = TaskSets::new(self.policies.specs(), self.cfg.seed, &self.cfg.sets).split(Split::Gate)?;
        let best = match plan.incumbent {
            Some(b) => self.dir.round(b).read::<GateReport>(files::GATE)?.candidate,
            None => base.gate.clone(),
        };
        let mut model = self.policies.load(Some(&rd.file(files::ADAPTER)))?;
        let candidate = self.policies.scorecard(&model, &tasks, plan.settings.sampling.max_new_tokens)?;
        let perplexity = self.policies.perplexity(&model);
        let pair = base.perplexity.zip(perplexity).map(|(base, candidate)| Perplexities { base, candidate });
        let drift = anchors.map(|a| a.divergence(&mut model)).transpose()?;
        if let Some(d) = drift.filter(|d| d.prompts > 0) {
            self.say(&format!(
                "  anchors: KL {:.4} nats per token, entropy {:.3} against the base's {:.3}",
                d.kl, d.entropy, d.base_entropy
            ));
        }
        // A non-finite number fails its check, which says so; files hold finite numbers only.
        let perplexity = perplexity.filter(|p| p.is_finite());
        let guards = GuardStats { base_mean_tokens: base.gate.mean_tokens(), perplexity: pair, anchors: drift };
        let decision = Gate::new(plan.settings.gate.clone()).decide(&best, &candidate, &guards)?;
        let anchors = drift.filter(|d| d.prompts > 0 && d.is_finite());
        let report = GateReport { candidate, perplexity, anchors, decision, secs: t0.elapsed().as_secs_f64() };
        rd.write(files::GATE, &report)?;
        Ok(report)
    }

    /// Incumbent and candidate on round `r`'s fresh confirm set.
    pub(super) fn confirm(&self, r: usize, rd: &RoundDir, plan: &RoundPlan) -> Result<ConfirmReport> {
        let t0 = Instant::now();
        let tasks = TaskSets::new(self.policies.specs(), self.cfg.seed, &self.cfg.sets).split(Split::Confirm(r))?;
        let max_new = plan.settings.sampling.max_new_tokens;
        let incumbent = self.policies.scorecard(&self.policies.load(self.adapter(plan.incumbent).as_deref())?, &tasks, max_new)?;
        let candidate = self.policies.scorecard(&self.policies.load(Some(&rd.file(files::ADAPTER)))?, &tasks, max_new)?;
        let confirmation = Gate::new(plan.settings.gate.clone()).confirm(&incumbent, &candidate)?;
        let report = ConfirmReport { incumbent, candidate, confirmation, secs: t0.elapsed().as_secs_f64() };
        rd.write(files::CONFIRM, &report)?;
        Ok(report)
    }
}

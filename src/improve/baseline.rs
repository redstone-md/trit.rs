//! The base model's evaluation when a run starts: its greedy results on the
//! gate set (the incumbent's until a round is accepted) and a calibration
//! table per level, which tells whether each family is worth improving.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::anchors::AnchorBase;
use super::config::{fixed_change, GoCriteria, ImproveConfig};
use super::curriculum::LevelStats;
use super::eval::LevelReport;
use super::ledger::files;
use super::metrics::Metrics;
use super::policy::Policies;
use super::scorecard::Scorecard;
use super::sets::{Purpose, Split, TaskSets};
use super::task::TaskSpec;
use super::throughput::Throughput;
use crate::models::Transformer;
use crate::{bail, Result, TritError};

/// Whether a family is worth improving.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FamilyGo {
    /// The family.
    pub family: String,
    /// Some level qualifies (see [`GoCriteria`]).
    pub go: bool,
    /// The qualifying levels.
    pub levels: Vec<u32>,
}

/// The base model on the gate set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BaseEval {
    /// Greedy results task by task.
    pub gate: Scorecard,
    /// Greedy and sampled metrics per level: the calibration table.
    pub levels: Vec<LevelReport>,
    /// The samples per level, the curriculum's first estimate.
    pub level_stats: Vec<LevelStats>,
    /// Perplexity of the guard text, if one is set.
    pub perplexity: Option<f64>,
    /// [`Transformer::base_fingerprint`](crate::models::Transformer::base_fingerprint)
    /// of the model evaluated.
    pub model_fingerprint: u64,
    /// [`Policies::guard_fingerprint`] of the guard text measured.
    pub guard_fingerprint: Option<u64>,
    /// [`Policies::prompt_fingerprint`] of the gate set: the tokenizer and
    /// the template its prompts were laid out with.
    pub prompt_fingerprint: u64,
    /// [`TaskFamily::version`](super::TaskFamily::version) of each family
    /// of the run that is not at version 0 (none in files written before
    /// versions: every family at 0).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub family_versions: BTreeMap<String, u32>,
    /// The settings fixed by `trit improve init` it was measured with, the
    /// reply budget among them, but the files
    /// ([`ImproveConfig::fixed_settings`]).
    pub settings: BTreeMap<String, Value>,
    /// The base model's replies to the anchor prompts (none without anchors).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchors: Option<AnchorBase>,
    /// Wall-clock time of the evaluation on the gate set.
    pub secs: f64,
}

impl BaseEval {
    /// Evaluate `model`, the base model of `policies` ([`Policies::load`]
    /// without an adapter), on the gate set of `cfg`: greedily and with `K`
    /// samples per task. `progress` sees the tasks answered, of how many,
    /// and what was processed for them.
    pub fn measure(
        policies: &Policies,
        model: &Transformer,
        cfg: &ImproveConfig,
        mut progress: impl FnMut(usize, usize, &Throughput),
    ) -> Result<Self> {
        let t0 = Instant::now();
        let tasks = TaskSets::new(policies.specs(), cfg.seed, &cfg.sets).split(Split::Gate)?;
        let rollout = cfg.sampling.rollout(true, cfg.sampling.samples, Purpose::BaseSamples.seed(cfg.seed));
        let mut done = 0;
        let rollouts = policies.answer(model, &tasks, rollout, |_, throughput| {
            done += 1;
            progress(done, tasks.len(), throughput);
            Ok(())
        })?;
        let mut levels = Vec::new();
        for spec in policies.specs() {
            for &level in &spec.levels {
                let of_level = rollouts.iter().filter(|r| r.task.family == spec.family.name() && r.task.level == level);
                let metrics = Metrics::of(of_level);
                levels.push(LevelReport { label: spec.label(level), family: spec.family.name().to_string(), level, metrics });
            }
        }
        let perplexity = policies.perplexity(model);
        if let Some(p) = perplexity.filter(|p| !p.is_finite()) {
            bail!(Config, "the base model's perplexity of the guard text is {p}: the guard needs a finite one");
        }
        Ok(Self {
            gate: Scorecard::greedy(&rollouts),
            level_stats: LevelStats::of(&rollouts),
            levels,
            perplexity,
            model_fingerprint: policies.fingerprint(),
            guard_fingerprint: policies.guard_fingerprint(),
            prompt_fingerprint: policies.prompt_fingerprint(&tasks)?,
            family_versions: family_versions(policies.specs()),
            settings: cfg.fixed_settings(false)?,
            anchors: None,
            secs: t0.elapsed().as_secs_f64(),
        })
    }

    /// Fails unless `policies` have the model, the guard text, the task
    /// families' versions and the tokenizer (with its template) this
    /// evaluation measured, and `cfg` its fixed settings (`path` is its
    /// file, beside the run's config.json).
    pub fn check(&self, policies: &Policies, cfg: &ImproveConfig, path: &Path) -> Result<()> {
        let differs =
            |what: String| TritError::config(format!("{what}: not the one {} measured (its fingerprint differs)", path.display()));
        if self.model_fingerprint != policies.fingerprint() {
            return Err(differs(format!("model {}", cfg.model.display())));
        }
        if self.guard_fingerprint != policies.guard_fingerprint() {
            let guard = cfg.guard.path.as_deref().map_or("none".into(), |p| p.display().to_string());
            return Err(differs(format!("guard text {guard}")));
        }
        let settings = cfg.fixed_settings(false)?;
        // A setting fixed after this run was initialised has the value it had then.
        let mut stored = ImproveConfig::absent_fixed_settings(false)?;
        stored.extend(self.settings.clone());
        if let Some(key) = fixed_change(&stored, &settings) {
            let value = |s: &BTreeMap<String, Value>| s.get(key).map_or("none".into(), Value::to_string);
            bail!(
                Config,
                "{}: {key} is {}, not {} as when {} was measured (it is fixed once a run is initialised)",
                path.with_file_name(files::CONFIG).display(),
                value(&settings),
                value(&stored),
                path.display()
            );
        }
        // Before the prompts: a family that changed is named, not the tokenizer.
        for spec in policies.specs() {
            let (name, now) = (spec.family.name(), spec.family.version());
            let then = self.family_versions.get(name).copied().unwrap_or(0);
            if now != then {
                bail!(
                    Config,
                    "{}: task family {name} is at version {now}, not {then} as when it was measured (its tasks or verdicts \
                     changed): start a new run",
                    path.display()
                );
            }
        }
        let gate = TaskSets::new(policies.specs(), cfg.seed, &cfg.sets).split(Split::Gate)?;
        if self.prompt_fingerprint != policies.prompt_fingerprint(&gate)? {
            let tokenizer = match &cfg.tokenizer {
                Some(path) => format!("tokenizer {}", path.display()),
                None => format!("tokenizer of model {}", cfg.model.display()),
            };
            return Err(differs(format!("{tokenizer} (with the chat template it brings)")));
        }
        Ok(())
    }

    /// Go or no-go per family under `criteria` (those of the run now,
    /// which may have changed since the base was evaluated).
    pub fn families(&self, criteria: &GoCriteria) -> Vec<FamilyGo> {
        let mut names: Vec<&str> = Vec::new();
        for l in &self.levels {
            if !names.contains(&l.family.as_str()) {
                names.push(&l.family);
            }
        }
        names.into_iter().map(|f| go(f, &self.levels, criteria)).collect()
    }

    /// Whether `family` may be trained on: it qualifies under `criteria`,
    /// or they are not enforced.
    pub fn allows(&self, family: &str, criteria: &GoCriteria) -> bool {
        !criteria.enforce || go(family, &self.levels, criteria).go
    }
}

/// [`TaskFamily::version`](super::TaskFamily::version) of each family of `specs` that is not 0.
fn family_versions(specs: &[TaskSpec]) -> BTreeMap<String, u32> {
    specs.iter().map(|s| (s.family.name().to_string(), s.family.version())).filter(|&(_, v)| v != 0).collect()
}

/// The verdict on `family` from its `levels`: a level qualifies when its
/// greedy pass@1 is at most [`GoCriteria::max_greedy`] and its pass@4
/// ([`GoCriteria::PASS_K`], whatever the number of samples) exceeds it by
/// [`GoCriteria::min_gap`] or more. Shares of whole tasks meet a bound they
/// equal however they round (as in [`Paired::reaches`]).
///
/// [`Paired::reaches`]: super::Paired::reaches
fn go(family: &str, levels: &[LevelReport], criteria: &GoCriteria) -> FamilyGo {
    let qualifies = |m: &Metrics| {
        let (Some(greedy), Some(pass_k)) = (m.pass1(), m.pass_at.get(&GoCriteria::pass_k(m.samples))) else { return false };
        greedy <= criteria.max_greedy + 1e-9 && pass_k - greedy >= criteria.min_gap - 1e-9
    };
    let levels: Vec<u32> = levels.iter().filter(|l| l.family == family && qualifies(&l.metrics)).map(|l| l.level).collect();
    FamilyGo { family: family.to_string(), go: !levels.is_empty(), levels }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::improve::metrics::fraction;
    use crate::improve::ReplyStats;

    fn level(family: &str, level: u32, greedy: f64, pass_k: f64) -> LevelReport {
        let metrics = Metrics {
            tasks: 10,
            samples: 4,
            greedy: Some(ReplyStats { passed: greedy, ..ReplyStats::default() }),
            pass_at: [(4, pass_k)].into(),
            ..Metrics::default()
        };
        LevelReport { label: format!("{family}:{level}"), family: family.into(), level, metrics }
    }

    #[test]
    fn families_go_with_a_level_of_headroom() {
        let c = GoCriteria::default();
        let levels = [level("a", 1, 0.95, 1.0), level("a", 2, 0.5, 0.7), level("a", 3, 0.1, 0.15), level("b", 1, 0.9, 1.0)];
        assert_eq!(go("a", &levels, &c), FamilyGo { family: "a".into(), go: true, levels: vec![2] });
        assert!(!go("b", &levels, &c).go);
        let base = BaseEval {
            gate: Scorecard::default(),
            levels: levels.to_vec(),
            level_stats: Vec::new(),
            perplexity: None,
            model_fingerprint: 0,
            guard_fingerprint: None,
            prompt_fingerprint: 0,
            family_versions: BTreeMap::new(),
            settings: BTreeMap::new(),
            anchors: None,
            secs: 0.0,
        };
        assert_eq!(base.families(&c), [go("a", &levels, &c), go("b", &levels, &c)]);
        assert!(base.allows("a", &c) && !base.allows("b", &c));
        assert!(base.allows("b", &GoCriteria { enforce: false, ..c }));
        // Criteria changed since the base was evaluated apply.
        assert!(base.allows("b", &GoCriteria { max_greedy: 0.9, min_gap: 0.05, ..c }));
        assert!(!base.allows("a", &GoCriteria { min_gap: 0.25, ..c }));
    }

    /// 17 of 20 tasks right greedily and 19 within 4 samples: 85% and a gap
    /// of 2 tasks, exactly the default bounds, which rounding misses.
    #[test]
    fn a_level_on_the_bounds_qualifies() {
        let mut l = level("a", 1, fraction(17, 20), fraction(19, 20));
        l.metrics.tasks = 20;
        assert!(fraction(19, 20) - fraction(17, 20) < GoCriteria::default().min_gap, "rounding makes the gap smaller");
        assert!(go("a", &[l.clone()], &GoCriteria::default()).go);
        l.metrics.pass_at.insert(4, fraction(18, 20));
        assert!(!go("a", &[l], &GoCriteria::default()).go);
    }

    /// With 8 samples a level whose pass@8 would qualify does not on
    /// pass@4; with 2 samples go reads pass@2.
    #[test]
    fn go_reads_pass_at_4_whatever_the_samples() {
        let c = GoCriteria::default();
        let mut l = level("a", 1, 0.25, 0.30);
        l.metrics.samples = 8;
        l.metrics.pass_at = [(1, 0.2), (2, 0.26), (4, 0.30), (8, 0.45)].into();
        assert!(!go("a", &[l.clone()], &c).go);
        l.metrics.pass_at.insert(4, 0.35);
        assert!(go("a", &[l], &c).go);
        let mut l = level("a", 1, 0.25, 0.30);
        l.metrics.samples = 2;
        l.metrics.pass_at = [(1, 0.2), (2, 0.35)].into();
        assert!(go("a", &[l], &c).go);
    }
}

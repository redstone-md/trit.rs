//! Settings of a self-improvement run, stored as its `config.json`, and
//! `key=value` overrides of them.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::curriculum::CurriculumConfig;
use super::gate::GateConfig;
use super::learn::AdapterTraining;
use super::replay::ReplayConfig;
use super::rollout::RolloutConfig;
use super::select::SelectConfig;
use super::task::TaskSpec;
use crate::inference::{ChatTemplate, SamplingConfig, Thinking};
use crate::storage::{read_json, write_json};
use crate::tokenizer::Tokenizer;
use crate::{bail, Result, TritError};

/// Everything a run needs, fixed by `trit improve init`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImproveConfig {
    /// The base model, which is never changed.
    pub model: PathBuf,
    /// Tokenizer overriding the one embedded in the model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer: Option<PathBuf>,
    /// Task families and levels ([`TaskSpec`]s, e.g. `arith:3x3-4x3`).
    pub families: Vec<String>,
    /// Seed every task set and sample derives from.
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub layout: Layout,
    #[serde(default)]
    pub sets: SetSizes,
    #[serde(default)]
    pub guard: GuardText,
    #[serde(default)]
    pub go: GoCriteria,
    #[serde(default)]
    pub sampling: RoundSampling,
    #[serde(default)]
    pub select: SelectConfig,
    #[serde(default)]
    pub replay: ReplayConfig,
    #[serde(default)]
    pub train: AdapterTraining,
    #[serde(default)]
    pub gate: GateConfig,
    #[serde(default)]
    pub curriculum: CurriculumConfig,
    #[serde(default)]
    pub schedule: Schedule,
}

/// Prompt template of a run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TemplateKind {
    /// ChatML when the tokenizer has its markers, else plain.
    #[default]
    Auto,
    /// ChatML.
    Chatml,
    /// The plain user/assistant prefixes.
    Plain,
}

/// How tasks are laid out as prompts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Layout {
    pub template: TemplateKind,
    /// User prefix of the plain template.
    pub user_prefix: String,
    /// Assistant prefix of the plain template.
    pub assistant_prefix: String,
    /// Let models that reason (`<think>`) do so; else an empty reasoning
    /// block is pre-filled.
    pub think: bool,
}

impl Default for Layout {
    fn default() -> Self {
        let (user_prefix, assistant_prefix) = (Self::USER_PREFIX.into(), Self::ASSISTANT_PREFIX.into());
        Self { template: TemplateKind::Auto, user_prefix, assistant_prefix, think: false }
    }
}

impl Layout {
    /// Default user prefix of the plain template.
    pub const USER_PREFIX: &'static str = "User: ";
    /// Default assistant prefix of the plain template.
    pub const ASSISTANT_PREFIX: &'static str = "Assistant:";

    /// The template for `tokenizer`.
    pub fn resolve(&self, tokenizer: &dyn Tokenizer) -> ChatTemplate {
        let plain = ChatTemplate::Plain { user: self.user_prefix.clone(), assistant: self.assistant_prefix.clone() };
        match self.template {
            TemplateKind::Auto => ChatTemplate::detect(tokenizer, self.think, plain),
            TemplateKind::Plain => plain,
            TemplateKind::Chatml => ChatTemplate::ChatMl { think: Thinking::detect(tokenizer, self.think) },
        }
    }
}

/// Tasks per family of the evaluation sets, which share no prompt with
/// each other or with any round's training tasks (see
/// [`TaskSets`](super::TaskSets)).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SetSizes {
    /// The gate set G every round is judged on.
    pub gate: usize,
    /// The sealed test set T, evaluated only by `trit improve eval --set final`.
    pub test: usize,
    /// The confirm set of a round that passes the gate, new in every round
    /// (also the size of the fresh set of `trit improve eval --set confirm`).
    pub confirm: usize,
}

impl Default for SetSizes {
    fn default() -> Self {
        Self { gate: 300, test: 500, confirm: 200 }
    }
}

/// General text whose perplexity guards against forgetting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GuardText {
    /// A text file (none: no perplexity guard).
    pub path: Option<PathBuf>,
    /// Tokens of it used.
    pub tokens: usize,
    /// Window of the perplexity measurement.
    pub seq_len: usize,
}

impl Default for GuardText {
    fn default() -> Self {
        Self { path: None, tokens: 16_384, seq_len: 512 }
    }
}

/// When a family is worth improving, judged on the base model's results
/// (a change of these settings after init applies to them).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GoCriteria {
    /// Refuse to run without a family that meets the criteria.
    pub enforce: bool,
    /// A level qualifies with greedy pass@1 at most this…
    pub max_greedy: f64,
    /// …and pass@K at least this much higher.
    pub min_gap: f64,
}

impl Default for GoCriteria {
    fn default() -> Self {
        Self { enforce: true, max_greedy: 0.85, min_gap: 0.10 }
    }
}

/// How a round samples its tasks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RoundSampling {
    /// Tasks per round (`P`).
    pub tasks: usize,
    /// Samples per task (`K`).
    pub samples: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    /// Most tokens per reply; longer replies are cut and fail. Fixed once a
    /// run is initialised.
    pub max_new_tokens: usize,
}

impl Default for RoundSampling {
    fn default() -> Self {
        let s = RolloutConfig::SAMPLING;
        Self {
            tasks: 192,
            samples: RolloutConfig::DEFAULT_SAMPLES,
            temperature: s.temperature,
            top_k: s.top_k,
            top_p: s.top_p,
            min_p: s.min_p,
            max_new_tokens: RolloutConfig::DEFAULT_MAX_NEW_TOKENS,
        }
    }
}

impl RoundSampling {
    /// Rollouts with `samples` samples (and a greedy reply if `greedy`) seeded by `seed`.
    pub fn rollout(&self, greedy: bool, samples: usize, seed: u64) -> RolloutConfig {
        let sampling = SamplingConfig {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
            ..RolloutConfig::SAMPLING
        };
        RolloutConfig { greedy, samples, sampling, max_new_tokens: self.max_new_tokens, seed }
    }
}

/// When a run stops.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Schedule {
    /// Rounds in all (`trit improve run --rounds`).
    pub rounds: usize,
    /// Stop after this many rejected rounds in a row.
    pub patience: usize,
}

impl Default for Schedule {
    fn default() -> Self {
        Self { rounds: 3, patience: 2 }
    }
}

impl ImproveConfig {
    /// Settings (sections, or single keys) that define the task sets and
    /// the base evaluation: fixed once a run is initialised, since every
    /// round is judged against results measured with them (the reply
    /// budget included: a longer one is no gain of the adapter).
    pub const FIXED: [&'static str; 8] = ["model", "tokenizer", "families", "seed", "layout", "sets", "guard", "sampling.max_new_tokens"];

    /// Default settings for improving `model` on `families`.
    pub fn new(model: impl Into<PathBuf>, families: Vec<String>) -> Self {
        Self {
            model: model.into(),
            tokenizer: None,
            families,
            seed: 0,
            layout: Layout::default(),
            sets: SetSizes::default(),
            guard: GuardText::default(),
            go: GoCriteria::default(),
            sampling: RoundSampling::default(),
            select: SelectConfig::default(),
            replay: ReplayConfig::default(),
            train: AdapterTraining::default(),
            gate: GateConfig::default(),
            curriculum: CurriculumConfig::default(),
            schedule: Schedule::default(),
        }
    }

    /// Read a `config.json`.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let cfg: Self = read_json(path)?;
        cfg.validate().map_err(|e| e.at(path))?;
        Ok(cfg)
    }

    /// Write it to `path`.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        write_json(path, self)
    }

    /// The task specs of the families.
    pub fn specs(&self) -> Result<Vec<TaskSpec>> {
        self.families.iter().map(|s| TaskSpec::parse(s)).collect()
    }

    /// Fails on settings a run cannot use.
    pub fn validate(&self) -> Result<()> {
        if self.families.is_empty() {
            bail!(Config, "no task family to improve");
        }
        let s = &self.sampling;
        let checks = [
            (self.sets.gate > 0 && self.sets.confirm > 0, "sets.gate and sets.confirm must be at least 1"),
            (s.tasks > 0 && s.samples > 0 && s.max_new_tokens > 0, "sampling.tasks, samples and max_new_tokens must be at least 1"),
            (self.select.per_task > 0, "select.per_task must be at least 1"),
            ((0.0..1.0).contains(&self.replay.fraction), "replay.fraction must be in [0, 1)"),
            (self.curriculum.low <= self.curriculum.high, "curriculum.low must not exceed curriculum.high"),
            ((0.0..=1.0).contains(&self.curriculum.decay), "curriculum.decay must be in [0, 1]"),
            ((0.0..=1.0).contains(&self.go.max_greedy), "go.max_greedy must be in [0, 1]"),
            ((-1.0..=1.0).contains(&self.go.min_gap), "go.min_gap must be in [-1, 1]"),
            (self.guard.seq_len > 0, "guard.seq_len must be at least 1"),
        ];
        if let Some((_, msg)) = checks.iter().find(|(ok, _)| !ok) {
            bail!(Config, "{msg}");
        }
        // Bad sampling settings are refused before a model is loaded.
        s.rollout(false, s.samples, self.seed).sampling.validate()?;
        self.train.validate()
    }

    /// Apply `key=value` assignments (see [`ImproveConfig::set`]); with
    /// `fixed` false, keys of [`ImproveConfig::FIXED`] are refused. Returns
    /// the full keys set. Nothing changes unless every assignment applies.
    pub fn apply(&mut self, assignments: &[String], fixed: bool) -> Result<Vec<String>> {
        let mut next = self.clone();
        let mut keys = Vec::new();
        for a in assignments.iter().flat_map(|a| split_assignments(a)) {
            let key = next.set(&a)?;
            if !fixed && Self::FIXED.iter().any(|f| key == *f || key.strip_prefix(f).is_some_and(|k| k.starts_with('.'))) {
                bail!(Config, "'{key}' is fixed when a run is initialised (see `trit improve init`)");
            }
            keys.push(key);
        }
        next.validate()?;
        *self = next;
        Ok(keys)
    }

    /// Set one value, `key=value`: `key` is a path (`gate.alpha`) or a name
    /// that only one setting has (`samples`, `lr`); `value` is JSON, or
    /// else text. Returns the full key.
    pub fn set(&mut self, assignment: &str) -> Result<String> {
        let Some((key, value)) = assignment.split_once('=') else { bail!(Config, "expected key=value, got '{assignment}'") };
        let mut tree = serde_json::to_value(&*self)?;
        let path = resolve_key(&tree, key.trim())?;
        let parsed = serde_json::from_str(value.trim()).unwrap_or_else(|_| Value::String(value.trim().to_string()));
        let mut attempt = |v: Value| -> Result<Self> {
            *pointer(&mut tree, &path) = v;
            Ok(serde_json::from_value(tree.clone())?)
        };
        let updated = attempt(parsed)
            .or_else(|_| attempt(Value::String(value.trim().to_string())))
            .map_err(|e| TritError::config(format!("{key}: {e}")))?;
        *self = updated;
        Ok(path.join("."))
    }
}

/// Split `a=1,b=2` into assignments; a comma only separates them when what
/// follows holds a `=` (so `targets=["q_proj","v_proj"]` stays whole).
pub fn split_assignments(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for part in text.split(',').filter(|p| !p.trim().is_empty()) {
        match out.last_mut() {
            Some(last) if !part.contains('=') => {
                last.push(',');
                last.push_str(part);
            }
            _ => out.push(part.to_string()),
        }
    }
    out
}

/// The path of the setting `key` names in the config `tree`.
fn resolve_key(tree: &Value, key: &str) -> Result<Vec<String>> {
    let parts: Vec<String> = key.split('.').map(str::to_string).collect();
    let exists = |path: &[String]| path.iter().try_fold(tree, |node, p| node.get(p)).is_some();
    if exists(&parts) {
        return Ok(parts);
    }
    let found: Vec<Vec<String>> = tree
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(_, v)| v.as_object().is_some_and(|o| o.contains_key(key)))
        .map(|(section, _)| vec![section.clone(), key.to_string()])
        .collect();
    match found.len() {
        1 => Ok(found.into_iter().next().expect("one")),
        0 => bail!(Config, "unknown setting '{key}' (see config.json)"),
        _ => {
            let names: Vec<String> = found.iter().map(|p| p.join(".")).collect();
            bail!(Config, "ambiguous setting '{key}': {}", names.join(", "))
        }
    }
}

/// The node at `path` of `tree`, which exists.
fn pointer<'a>(tree: &'a mut Value, path: &[String]) -> &'a mut Value {
    path.iter().fold(tree, |node, p| node.get_mut(p).expect("resolved path"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::improve::Reward;

    fn config() -> ImproveConfig {
        ImproveConfig::new("m.trit", vec!["arith:4x3".into()])
    }

    #[test]
    fn settings_are_set_by_path_or_unique_name() {
        let mut c = config();
        let keys = c.apply(&["samples=8,lr=2e-4".into(), "gate.alpha=0.1".into(), "reward=shuffled".into()], false).unwrap();
        assert_eq!(keys, ["sampling.samples", "train.lr", "gate.alpha", "select.reward"]);
        assert_eq!((c.sampling.samples, c.train.lr, c.gate.alpha, c.select.reward), (8, 2e-4, 0.1, Reward::Shuffled));
        c.set("layers=14..").unwrap();
        c.set("train.layers=3").unwrap();
        assert_eq!(c.train.layers.unwrap().to_string(), "3");
        c.set(r#"targets=["q_proj","v_proj"]"#).unwrap();
        assert_eq!(c.train.targets, ["q_proj", "v_proj"]);
        assert_eq!(split_assignments(r#"targets=["a","b"],rounds=2,"#), [r#"targets=["a","b"]"#, "rounds=2"]);
        c.set("guard.path=general.txt").unwrap();
        assert_eq!(c.guard.path.as_deref(), Some(Path::new("general.txt")));
    }

    #[test]
    fn bad_settings_are_refused() {
        let mut c = config();
        let err = |c: &mut ImproveConfig, a: &str, fixed: bool| c.apply(&[a.to_string()], fixed).unwrap_err().to_string();
        assert!(err(&mut c, "alpha=1", true).contains("ambiguous setting 'alpha': gate.alpha, train.alpha"));
        assert!(err(&mut c, "nope=1", true).contains("unknown setting 'nope'"));
        assert!(err(&mut c, "samples=many", true).contains("samples"));
        assert!(err(&mut c, "samples", true).contains("expected key=value"));
        assert!(err(&mut c, "samples=0", true).contains("at least 1"));
        assert!(err(&mut c, "temperature=-1", true).contains("'temperature' must be a number >= 0"));
        assert!(err(&mut c, "top_p=1.5", true).contains("'top_p' must be between 0 and 1"));
        assert!(err(&mut c, "seed=3", false).contains("'seed' is fixed"));
        assert!(err(&mut c, "sets.gate=3", false).contains("'sets.gate' is fixed"));
        assert!(err(&mut c, "max_new_tokens=64", false).contains("'sampling.max_new_tokens' is fixed"));
        assert!(err(&mut c, "max_greedy=85", false).contains("go.max_greedy must be in [0, 1]"));
        c.apply(&["sampling.tasks=64".into(), "train.max_len=64".into()], false).unwrap();
        c.apply(&["seed=3".into()], true).unwrap();
        assert_eq!(c.seed, 3);
    }

    #[test]
    fn configs_roundtrip_and_reject_unknown_fields() {
        let dir = crate::testing::TempDir::new("improve-config");
        let mut c = config();
        c.set("rounds=5").unwrap();
        c.save(dir.file("config.json")).unwrap();
        assert_eq!(ImproveConfig::load(dir.file("config.json")).unwrap(), c);
        std::fs::write(dir.file("bad.json"), r#"{"model": "m", "families": ["arith"], "gate": {"alpah": 1}}"#).unwrap();
        let err = ImproveConfig::load(dir.file("bad.json")).unwrap_err().to_string();
        assert!(err.contains("alpah"), "{err}");
        let partial: ImproveConfig = serde_json::from_str(r#"{"model": "m", "families": ["arith"]}"#).unwrap();
        assert_eq!(partial.sampling, RoundSampling::default());
    }
}

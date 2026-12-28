//! Settings of a self-improvement run, stored as its `config.json`, and
//! `key=value` overrides of them.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::anchors::AnchorConfig;
use super::curriculum::CurriculumConfig;
use super::gate::GateConfig;
use super::learn::AdapterTraining;
use super::replay::ReplayConfig;
use super::rollout::RolloutConfig;
use super::select::SelectConfig;
use super::task::TaskSpec;
use crate::inference::{Layout, SamplingConfig};
use crate::storage::{read_json, write_json};
use crate::{bail, Result, TritError};

mod validate;

pub(crate) use validate::{count, ensure, share};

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
    /// Absent from the config.json of a run initialised before anchors
    /// existed: none.
    #[serde(default = "AnchorConfig::none")]
    pub anchors: AnchorConfig,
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
    /// …and pass@4 ([`GoCriteria::PASS_K`]) at least this much higher.
    pub min_gap: f64,
}

impl GoCriteria {
    /// The k of the pass@k the criteria read: 4, the plan's pass@4
    /// (estimated from all `K` samples when there are more), or every
    /// sample when there are fewer.
    pub const PASS_K: usize = 4;

    /// The k of the pass@k read with `samples` per task: [`Self::PASS_K`],
    /// or `samples` when fewer.
    pub fn pass_k(samples: usize) -> usize {
        Self::PASS_K.min(samples)
    }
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
    /// budget included: a longer one is no gain of the adapter), and the
    /// anchors, whose base replies are sampled once.
    pub const FIXED: [&'static str; 9] =
        ["model", "tokenizer", "families", "seed", "layout", "sets", "guard", "anchors", "sampling.max_new_tokens"];

    /// The fixed settings that name files: the base evaluation fingerprints
    /// what they hold, and a config.json written by hand may name them
    /// relative to the run.
    pub const FILES: [&'static str; 4] = ["model", "tokenizer", "guard.path", "anchors.path"];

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
            anchors: AnchorConfig::default(),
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

    /// These settings with relative paths of files (the model, tokenizer,
    /// guard text and anchor prompts) taken from `root`.
    pub fn rooted(&self, root: &Path) -> Self {
        let at = |p: &Path| if p.is_relative() { root.join(p) } else { p.to_path_buf() };
        let mut cfg = self.clone();
        cfg.model = at(&self.model);
        cfg.tokenizer = self.tokenizer.as_deref().map(at);
        cfg.guard.path = self.guard.path.as_deref().map(at);
        cfg.anchors.path = self.anchors.path.as_deref().map(at);
        cfg
    }

    /// The task specs of the families.
    pub fn specs(&self) -> Result<Vec<TaskSpec>> {
        self.families.iter().map(|s| TaskSpec::parse(s)).collect()
    }

    /// Apply `key=value` assignments (see [`ImproveConfig::set`]); with
    /// `fixed` false, the settings of [`ImproveConfig::FIXED`] cannot
    /// change, whether named (`seed=3`) or assigned with their section
    /// (`sampling={...}`). Returns the full keys set. Nothing changes
    /// unless every assignment applies.
    pub fn apply(&mut self, assignments: &[String], fixed: bool) -> Result<Vec<String>> {
        let refuse = |key: &str| TritError::config(format!("'{key}' is fixed when a run is initialised (see `trit improve init`)"));
        let mut next = self.clone();
        let mut keys = Vec::new();
        for a in assignments.iter().flat_map(|a| split_assignments(a)) {
            let key = next.set(&a)?;
            if !fixed && Self::FIXED.iter().any(|f| key == *f || key.strip_prefix(f).is_some_and(|k| k.starts_with('.'))) {
                return Err(refuse(&key));
            }
            keys.push(key);
        }
        if !fixed {
            if let Some(key) = fixed_change(&self.fixed_settings(true)?, &next.fixed_settings(true)?) {
                return Err(refuse(key));
            }
        }
        next.validate()?;
        *self = next;
        Ok(keys)
    }

    /// The value of every setting of [`ImproveConfig::FIXED`] it has, by
    /// key; without the [`ImproveConfig::FILES`] unless `files`.
    pub fn fixed_settings(&self, files: bool) -> Result<BTreeMap<String, Value>> {
        let mut tree = serde_json::to_value(self)?;
        for key in Self::FILES.iter().filter(|_| !files) {
            let (section, name) = key.rsplit_once('.').unwrap_or(("", key));
            let section = section.split('.').filter(|p| !p.is_empty()).try_fold(&mut tree, |node, p| node.get_mut(p));
            if let Some(section) = section.and_then(Value::as_object_mut) {
                section.remove(name);
            }
        }
        let at = |key: &str| key.split('.').try_fold(&tree, |node, p| node.get(p)).cloned();
        Ok(Self::FIXED.iter().filter_map(|&key| Some((key.to_string(), at(key)?))).collect())
    }

    /// [`ImproveConfig::fixed_settings`] of a config.json naming only what
    /// every run names (the model, the families): what a run initialised
    /// before a fixed setting existed had in its place.
    pub(crate) fn absent_fixed_settings(files: bool) -> Result<BTreeMap<String, Value>> {
        let bare: Self = serde_json::from_value(serde_json::json!({ "model": "", "families": [] }))?;
        bare.fixed_settings(files)
    }

    /// Set one value, `key=value`: `key` is a path (`gate.alpha`) or a name
    /// that only one setting has (`samples`, `lr`); `value` is JSON, or
    /// else text, or for a list its items as text separated by commas
    /// (`targets=q_proj,v_proj`). Returns the full key.
    pub fn set(&mut self, assignment: &str) -> Result<String> {
        let Some((key, value)) = assignment.split_once('=') else { bail!(Config, "expected key=value, got '{assignment}'") };
        let mut tree = serde_json::to_value(&*self)?;
        let path = resolve_key(&tree, key.trim())?;
        let parsed = serde_json::from_str(value.trim()).unwrap_or_else(|_| Value::String(value.trim().to_string()));
        let is_list = pointer(&mut tree, &path).is_array();
        let mut attempt = |v: Value| -> Result<Self> {
            *pointer(&mut tree, &path) = v;
            Ok(serde_json::from_value(tree.clone())?)
        };
        let text = value.trim();
        let updated = match parsed {
            Value::String(items) if is_list => list_items(&items).and_then(attempt),
            parsed => attempt(parsed).or_else(|_| attempt(Value::String(text.to_string()))),
        };
        let updated = updated.map_err(|e| TritError::config(format!("{key}: {e}")))?;
        // A number beyond the range of an `f32` (1e39) is taken as infinite, which
        // would be stored as null and read back by no later assignment.
        if serde_json::to_value(&updated).and_then(serde_json::from_value::<Self>).is_err() {
            bail!(Config, "{}: {} is out of range", path.join("."), value.trim());
        }
        *self = updated;
        Ok(path.join("."))
    }
}

/// A list given as text, its items separated by commas (`q_proj,v_proj`).
/// Fails on an empty item, and on brackets or quotes, those of a JSON list
/// with a mistake.
fn list_items(text: &str) -> Result<Value> {
    if text.contains(['[', ']', '"']) {
        // The parser's error says where it goes wrong.
        return Ok(serde_json::from_str::<Vec<String>>(text)?.into());
    }
    let items: Vec<&str> = text.split(',').map(str::trim).collect();
    if items.contains(&"") {
        bail!(Config, "an empty name in the list '{text}'");
    }
    Ok(items.into())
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

/// The first setting of [`ImproveConfig::FIXED`] whose value differs
/// between two [`ImproveConfig::fixed_settings`].
pub(crate) fn fixed_change(a: &BTreeMap<String, Value>, b: &BTreeMap<String, Value>) -> Option<&'static str> {
    ImproveConfig::FIXED.into_iter().find(|&key| a.get(key) != b.get(key))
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
mod tests;

//! Anchor prompts: general prompts the task families do not exercise. The
//! base model's replies to them, sampled once by `trit improve init`, are
//! what the KL and entropy guards compare candidates on and what rounds
//! distil (see `docs/improve-anchors.md`).

mod divergence;
mod replies;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

pub use divergence::AnchorStats;
pub use replies::{AnchorBase, AnchorReply, Anchors};

use super::config::ImproveConfig;
use super::policy::Policies;
use super::seed::name_hash;
use super::sets::{messages_key, task_key, Split, TaskSets};
use super::task::level_label;
use crate::inference::{ChatMessage, Role};
use crate::storage::read_text;
use crate::{bail, Result};

/// The built-in anchor prompts, one per line (the file format of
/// [`AnchorConfig::path`]).
pub const BUILTIN: &str = include_str!("builtin.txt");

/// Where the anchor prompts of a run come from, how long the base model's
/// replies to them may be and how many are held out for the guards. Fixed
/// once a run is initialised.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AnchorConfig {
    /// Use the built-in list ([`BUILTIN`]).
    pub builtin: bool,
    /// A text file of anchor prompts, one per line (with the built-in ones
    /// if `builtin`).
    pub path: Option<PathBuf>,
    /// Most tokens of a base reply.
    pub reply_tokens: usize,
    /// Share of the anchors held out for the guards; the others are distilled.
    pub guard_share: f64,
}

impl Default for AnchorConfig {
    fn default() -> Self {
        Self { builtin: true, path: None, reply_tokens: 128, guard_share: 0.4 }
    }
}

impl AnchorConfig {
    /// No anchors: what a config.json without the section means (runs
    /// initialised before anchors existed).
    pub fn none() -> Self {
        Self { builtin: false, ..Self::default() }
    }

    /// Whether it names no anchor prompt.
    pub fn is_none(&self) -> bool {
        !self.builtin && self.path.is_none()
    }
}

/// What an anchor is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AnchorRole {
    /// Held out: the guards compare candidates on its base reply.
    Guard,
    /// Distilled: rounds train on its base reply.
    Distil,
}

/// An anchor prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct Anchor {
    /// The prompt as written (escapes resolved).
    pub text: String,
    /// Where it was written: `built-in line 12`, `anchors.txt line 3`.
    pub origin: String,
    /// [`name_hash`] of the text.
    pub id: u64,
    /// What it is for.
    pub role: AnchorRole,
}

impl Anchor {
    /// The conversation it asks: one user message.
    pub fn messages(&self) -> [ChatMessage; 1] {
        [ChatMessage::new(Role::User, &self.text)]
    }
}

/// The anchor prompts of a run, the built-in ones first, each with its role.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AnchorSet {
    anchors: Vec<Anchor>,
}

impl AnchorSet {
    /// The anchors `cfg` names: the built-in ones, a file's, both or none.
    /// Fails on a file that cannot be read, holds no prompt or repeats one,
    /// or on more than [`ImproveConfig::MAX_ANCHORS`].
    pub fn of(cfg: &AnchorConfig) -> Result<Self> {
        let mut anchors = if cfg.builtin { prompts(BUILTIN, "built-in")? } else { Vec::new() };
        if let Some(path) = &cfg.path {
            let name = path.display().to_string();
            let own = prompts(&read_text(path)?, &name)?;
            let with = if cfg.builtin { format!(" (with the {} built-in ones)", anchors.len()) } else { String::new() };
            let n = anchors.len() + own.len();
            if n > ImproveConfig::MAX_ANCHORS {
                bail!(Config, "{name}: {n} anchor prompts{with}; at most {}", ImproveConfig::MAX_ANCHORS);
            }
            for anchor in &own {
                if anchors.iter().any(|a| a.text == anchor.text) {
                    let line = anchor.origin.rsplit(' ').next().unwrap_or_default();
                    bail!(Config, "{name}: line {line} repeats a built-in anchor prompt (set anchors.builtin=false to use the file alone)");
                }
            }
            anchors.extend(own);
        }
        Ok(Self::split(anchors, cfg.guard_share))
    }

    /// `anchors` with their roles: ordered by the hash of their text (then
    /// the text), the first `round(n × guard_share)` are held out for the
    /// guards, whatever their order.
    fn split(mut anchors: Vec<Anchor>, guard_share: f64) -> Self {
        let mut order: Vec<usize> = (0..anchors.len()).collect();
        order.sort_by(|&a, &b| (anchors[a].id, &anchors[a].text).cmp(&(anchors[b].id, &anchors[b].text)));
        let guards = (anchors.len() as f64 * guard_share.clamp(0.0, 1.0)).round() as usize;
        for (rank, &i) in order.iter().enumerate() {
            anchors[i].role = if rank < guards { AnchorRole::Guard } else { AnchorRole::Distil };
        }
        Self { anchors }
    }

    /// The anchors, in order.
    pub fn anchors(&self) -> &[Anchor] {
        &self.anchors
    }

    /// Whether there is none.
    pub fn is_empty(&self) -> bool {
        self.anchors.is_empty()
    }

    /// Number of anchors.
    pub fn len(&self) -> usize {
        self.anchors.len()
    }

    /// Fails if an anchor is a prompt of the evaluation sets of `sets` (the
    /// gate, test and fresh sets and the confirm sets of `rounds` rounds):
    /// distilling it would train on an evaluation task.
    pub fn check_disjoint(&self, sets: &TaskSets, rounds: usize) -> Result<()> {
        if self.is_empty() {
            return Ok(());
        }
        let keys: HashMap<String, &Anchor> = self.anchors.iter().map(|a| (messages_key(&a.messages()), a)).collect();
        let splits = [(Split::Gate, "gate set".to_string()), (Split::Test, "test set".into()), (Split::Fresh, "fresh set".into())];
        let confirms = (1..=rounds).map(|r| (Split::Confirm(r), format!("confirm set of round {r}")));
        for (split, name) in splits.into_iter().chain(confirms) {
            for task in sets.split(split)? {
                if let Some(anchor) = keys.get(&task_key(&task)) {
                    let label = level_label(sets.specs(), &task.family, task.level);
                    bail!(
                        Config,
                        "anchor prompt {} is a prompt of the run's {name} ({label}): anchors must not be evaluation tasks",
                        anchor.origin
                    );
                }
            }
        }
        Ok(())
    }

    /// The prompt ids of every anchor, laid out by `policies` without
    /// reasoning ([`Policies::anchor_prompt`]); fails for one whose ids and a
    /// reply of `reply_tokens` do not fit the model's context.
    pub fn prompt_ids(&self, policies: &Policies, reply_tokens: usize) -> Result<Vec<Vec<u32>>> {
        let max = policies.max_seq_len();
        self.anchors
            .iter()
            .map(|a| {
                let ids = policies.anchor_prompt(&a.text)?;
                let n = ids.len().saturating_add(reply_tokens);
                if n > max {
                    bail!(
                        Config,
                        "anchor prompt {} takes {n} tokens with its reply budget of {reply_tokens} (anchors.reply_tokens): more than \
                         the model's context of {max}; shorten it or lower anchors.reply_tokens",
                        a.origin
                    );
                }
                Ok(ids)
            })
            .collect()
    }
}

/// The anchor prompts of `text` in the format of [`AnchorConfig::path`]
/// (`source` names it in errors and origins): one per line, surrounding
/// whitespace trimmed, empty lines and lines starting with `#` skipped,
/// `\n` and `\\` unescaped, a byte-order mark first left out. Fails
/// without a prompt or on a repeated one.
fn prompts(text: &str, source: &str) -> Result<Vec<Anchor>> {
    let mut out: Vec<Anchor> = Vec::new();
    let mut lines: HashMap<String, usize> = HashMap::new();
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let text = unescape(line);
        if let Some(first) = lines.insert(text.clone(), i + 1) {
            bail!(Config, "{source}: line {} repeats the anchor prompt of line {first}", i + 1);
        }
        out.push(Anchor { id: name_hash(&text), text, origin: format!("{source} line {}", i + 1), role: AnchorRole::Distil });
    }
    if out.is_empty() {
        bail!(Config, "{source}: no anchor prompt (one per line; lines starting with # are comments)");
    }
    Ok(out)
}

/// `line` with `\n` read as a line break and `\\` as a backslash.
fn unescape(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        match (c, chars.clone().next()) {
            ('\\', Some('n')) => {
                out.push('\n');
                chars.next();
            }
            ('\\', Some('\\')) => {
                out.push('\\');
                chars.next();
            }
            _ => out.push(c),
        }
    }
    out
}

//! The base model's replies to the anchor prompts: sampled once by
//! `trit improve init`, stored in `anchors.jsonl` and pinned by the
//! fingerprint `base_eval.json` keeps of them.

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

use super::{AnchorRole, AnchorSet};
use crate::improve::baseline::BaseEval;
use crate::improve::ledger::{files, require_lines, write_lines, RunDir};
use crate::improve::policy::{fold_ids, Policies};
use crate::improve::rollout::RolloutConfig;
use crate::improve::seed::{derive_seed, name_hash};
use crate::improve::select::TrainRecord;
use crate::improve::sets::Purpose;
use crate::improve::throughput::Throughput;
use crate::inference::SamplingConfig;
use crate::models::Transformer;
use crate::{bail, Result};

/// The family of the training examples distilled from anchor replies.
pub(crate) const ANCHOR_FAMILY: &str = "anchor";

/// A line of `anchors.jsonl`: an anchor prompt and the base model's reply, sampled.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnchorReply {
    /// [`name_hash`] of the prompt text (the task id of its training records).
    pub id: u64,
    /// What the anchor is for.
    pub role: AnchorRole,
    /// The prompt as written (escapes resolved).
    pub prompt: String,
    /// Laid out by the run's template without reasoning, ready for the reply.
    pub prompt_ids: Vec<u32>,
    /// Seed of the reply: `derive_seed(Purpose::Anchors.seed(run seed), &[id])`.
    pub seed: u64,
    /// The reply's text (for reading only).
    pub reply: String,
    /// Exactly as generated, the stop token included.
    pub reply_ids: Vec<u32>,
    /// Cut at `anchors.reply_tokens`: measured by the guards, not distilled.
    pub truncated: bool,
}

/// The base model on the anchors, as `base_eval.json` records it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnchorBase {
    /// Anchors held out for the guards.
    pub guard: usize,
    /// Anchors distilled.
    pub distil: usize,
    /// Replies cut at `anchors.reply_tokens`.
    pub truncated: usize,
    /// Mean tokens of a reply.
    pub mean_tokens: f64,
    /// [`Anchors::fingerprint`] of `anchors.jsonl`.
    pub fingerprint: u64,
    /// Wall-clock time of the replies.
    pub secs: f64,
}

impl AnchorBase {
    /// A warning when more than a fifth of the replies were cut at
    /// `reply_tokens`, else `None`.
    pub fn cut_warning(&self, reply_tokens: usize) -> Option<String> {
        let n = self.guard + self.distil;
        (self.truncated * 5 > n).then(|| {
            format!(
                "warning: {} of {n} anchor replies were cut at {reply_tokens} tokens (anchors.reply_tokens): they still count for the \
                 KL and entropy guards but are not distilled; for a new run, shorten the prompts or raise anchors.reply_tokens",
                self.truncated
            )
        })
    }
}

/// The anchors of a run with the base model's replies, in the order of
/// their [`AnchorSet`].
#[derive(Debug, Clone, PartialEq)]
pub struct Anchors {
    replies: Vec<AnchorReply>,
}

impl Anchors {
    /// The anchors of `replies`.
    pub fn new(replies: Vec<AnchorReply>) -> Self {
        Self { replies }
    }

    /// Sample `model`'s reply to every anchor of `set` (temperature 1,
    /// unfiltered: the model's own distribution) of at most `reply_tokens`,
    /// each with its own seed derived from `run_seed`, so that a reply
    /// depends only on the model, the prompt and the seed. `progress` sees
    /// the anchors answered, of how many, and what was processed for them.
    pub fn measure(
        set: &AnchorSet,
        policies: &Policies,
        model: &Transformer,
        reply_tokens: usize,
        run_seed: u64,
        mut progress: impl FnMut(usize, usize, &Throughput),
    ) -> Result<Self> {
        let ids = set.prompt_ids(policies, reply_tokens)?;
        let cfg =
            RolloutConfig { greedy: false, samples: 1, sampling: SamplingConfig::UNFILTERED, max_new_tokens: reply_tokens, seed: run_seed };
        let mut sampler = policies.sampler(model, policies.direct().clone(), cfg);
        let seed = Purpose::Anchors.seed(run_seed);
        let mut replies = Vec::with_capacity(set.len());
        for (anchor, prompt_ids) in set.anchors().iter().zip(ids) {
            let seed = derive_seed(seed, &[anchor.id]);
            let reply = sampler.reply(&prompt_ids, Some(seed))?;
            replies.push(AnchorReply {
                id: anchor.id,
                role: anchor.role,
                prompt: anchor.text.clone(),
                prompt_ids,
                seed,
                reply: reply.text,
                reply_ids: reply.tokens,
                truncated: reply.truncated,
            });
            progress(replies.len(), set.len(), sampler.throughput());
        }
        Ok(Self { replies })
    }

    /// The anchors of the run in `dir`, which must be those `base` measured
    /// (none if it measured none). A missing `anchors.jsonl` is an error
    /// naming it, not an empty set.
    pub fn open(dir: &RunDir, base: &BaseEval) -> Result<Option<Self>> {
        let Some(measured) = &base.anchors else { return Ok(None) };
        let path = dir.file(files::ANCHORS);
        let this = Self { replies: require_lines(&path)? };
        if this.fingerprint() != measured.fingerprint {
            let base_eval = dir.file(files::BASE_EVAL);
            bail!(Format, "{}: not the anchor replies {} measured (its fingerprint differs)", path.display(), base_eval.display());
        }
        Ok(Some(this))
    }

    /// Write them to the `anchors.jsonl` of `dir`, atomically.
    pub fn write(&self, dir: &RunDir) -> Result<()> {
        write_lines(&dir.file(files::ANCHORS), &self.replies)
    }

    /// The replies, in order.
    pub fn replies(&self) -> &[AnchorReply] {
        &self.replies
    }

    /// `n` of the distil anchors' complete replies (all of them if there
    /// are fewer), in a random order of `seed`, as training examples of
    /// `round`: a cut reply would not teach the base model's way of ending.
    pub fn records(&self, round: usize, n: usize, seed: u64) -> Vec<TrainRecord> {
        let mut pool: Vec<&AnchorReply> = self.replies.iter().filter(|r| r.role == AnchorRole::Distil && !r.truncated).collect();
        pool.shuffle(&mut StdRng::seed_from_u64(seed));
        let record = |r: &AnchorReply| TrainRecord {
            round,
            task: r.id,
            family: ANCHOR_FAMILY.into(),
            level: 0,
            replay: false,
            anchor: true,
            prompt_ids: r.prompt_ids.clone(),
            completion_ids: r.reply_ids.clone(),
        };
        pool.into_iter().take(n).map(record).collect()
    }

    /// A hash of every reply's id, role, seed, prompt ids, reply ids and
    /// cut flag: what the guards and the distillation read (the texts are
    /// left out).
    pub fn fingerprint(&self) -> u64 {
        self.replies.iter().fold(name_hash("anchors"), |h, r| {
            let h = derive_seed(h, &[r.id, r.role as u64, r.seed, r.truncated.into(), r.prompt_ids.len() as u64]);
            let h = fold_ids(h, &r.prompt_ids);
            fold_ids(derive_seed(h, &[r.reply_ids.len() as u64]), &r.reply_ids)
        })
    }

    /// What `base_eval.json` records of them, sampled in `secs`.
    pub fn summary(&self, secs: f64) -> AnchorBase {
        let count = |role| self.replies.iter().filter(|r| r.role == role).count();
        let tokens: usize = self.replies.iter().map(|r| r.reply_ids.len()).sum();
        AnchorBase {
            guard: count(AnchorRole::Guard),
            distil: count(AnchorRole::Distil),
            truncated: self.replies.iter().filter(|r| r.truncated).count(),
            mean_tokens: if self.replies.is_empty() { 0.0 } else { tokens as f64 / self.replies.len() as f64 },
            fingerprint: self.fingerprint(),
            secs,
        }
    }
}

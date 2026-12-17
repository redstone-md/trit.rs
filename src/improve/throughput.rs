//! Tokens processed while answering tasks and the time it took.

use serde::{Deserialize, Serialize};

use crate::inference::GenerationStats;
use crate::stats::per_second;

/// Tokens processed and the time it took.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Throughput {
    /// Prompt tokens prefilled: a task's prompt once per
    /// [`RolloutSampler::rollouts`](super::RolloutSampler::rollouts), a bare
    /// prompt once per [`RolloutSampler::reply`](super::RolloutSampler::reply).
    pub prefill_tokens: usize,
    /// Time spent prefilling prompts.
    pub prefill_secs: f64,
    /// Last prompt tokens fed again to resume a task's later replies (one
    /// per reply after the first, or per group of replies decoded together
    /// after the first group, at the cost of a decoded token; not part of
    /// the prefill).
    #[serde(default)]
    pub resumed_tokens: usize,
    /// Time spent feeding them.
    #[serde(default)]
    pub resumed_secs: f64,
    /// Tokens generated.
    pub generated_tokens: usize,
    /// Time spent generating.
    pub decode_secs: f64,
    /// Forward passes of the model while generating: a pass decoding several
    /// replies together counts once (a group counts the passes of its
    /// longest reply), and so does the pass over the prompt, whole or
    /// resumed, that gave every reply of a group its first token.
    #[serde(default)]
    pub decode_passes: usize,
    /// Most replies decoded together (1: one after another). A maximum, not
    /// a count: [`Throughput::since`] keeps it.
    #[serde(default)]
    pub most_rows: usize,
}

impl Throughput {
    /// Count replies decoded together (one: alone): the prompt fed once for
    /// all of them, whole or `resumed` (only its last token fed), their
    /// tokens and time ([`GenerationStats::total`]), and their passes, which
    /// they shared (the most of any, not the total), with the prompt's pass
    /// that gave their first tokens. A reply cut at its budget is not fed
    /// its last token, so without that pass a group of replies cut at `n`
    /// tokens would read `n - 1` passes, and replies of one token none.
    pub(super) fn add(&mut self, replies: &[&GenerationStats], resumed: bool) {
        let s = GenerationStats::total(replies.iter().copied());
        if resumed {
            self.resumed_tokens += s.prompt_tokens;
            self.resumed_secs += s.prefill_secs;
        } else {
            self.prefill_tokens += s.prompt_tokens;
            self.prefill_secs += s.prefill_secs;
        }
        self.generated_tokens += s.generated_tokens;
        self.decode_secs += s.decode_secs;
        let prompt_pass = usize::from(s.generated_tokens > 0);
        self.decode_passes += replies.iter().map(|r| r.decode_passes).max().unwrap_or(0) + prompt_pass;
        self.most_rows = self.most_rows.max(replies.len());
    }

    /// What was processed since `earlier` (a copy of these totals).
    pub fn since(&self, earlier: &Self) -> Self {
        Self {
            prefill_tokens: self.prefill_tokens - earlier.prefill_tokens,
            prefill_secs: self.prefill_secs - earlier.prefill_secs,
            resumed_tokens: self.resumed_tokens - earlier.resumed_tokens,
            resumed_secs: self.resumed_secs - earlier.resumed_secs,
            generated_tokens: self.generated_tokens - earlier.generated_tokens,
            decode_secs: self.decode_secs - earlier.decode_secs,
            decode_passes: self.decode_passes - earlier.decode_passes,
            most_rows: self.most_rows,
        }
    }

    /// Prompt tokens fed per second.
    pub fn prefill_tokens_per_sec(&self) -> f64 {
        per_second(self.prefill_tokens, self.prefill_secs)
    }

    /// Tokens generated per second.
    pub fn decode_tokens_per_sec(&self) -> f64 {
        per_second(self.generated_tokens, self.decode_secs)
    }
}

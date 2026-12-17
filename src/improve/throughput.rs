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
    /// per reply, at the cost of a decoded token; not part of the prefill).
    #[serde(default)]
    pub resumed_tokens: usize,
    /// Time spent feeding them.
    #[serde(default)]
    pub resumed_secs: f64,
    /// Tokens generated.
    pub generated_tokens: usize,
    /// Time spent generating.
    pub decode_secs: f64,
}

impl Throughput {
    /// Count a reply whose prompt was `resumed` (only its last token fed) or prefilled.
    pub(super) fn add(&mut self, s: &GenerationStats, resumed: bool) {
        if resumed {
            self.resumed_tokens += s.prompt_tokens;
            self.resumed_secs += s.prefill_secs;
        } else {
            self.prefill_tokens += s.prompt_tokens;
            self.prefill_secs += s.prefill_secs;
        }
        self.generated_tokens += s.generated_tokens;
        self.decode_secs += s.decode_secs;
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

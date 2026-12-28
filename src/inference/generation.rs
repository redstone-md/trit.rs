//! Options, outcomes and statistics of a generation call.

use super::SamplingConfig;
use crate::kernels::softmax::log_sum_exp;
use crate::stats::per_second;
use crate::tokenizer::Tokenizer;
use crate::{bail, Result};

/// Options of one generation call.
#[derive(Debug, Clone)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    pub sampling: SamplingConfig,
    /// Stop when the tokenizer's end-of-text id is produced.
    pub eos_id: Option<u32>,
    /// Additional token ids that end generation.
    pub stop_tokens: Vec<u32>,
    /// Token opening a conversation turn. Recurrent layers save their state
    /// before its last occurrence in the prompt rather than at the end, so a
    /// resent conversation whose reply header is rendered differently (e.g.
    /// without an empty think block) still resumes from the checkpoint.
    pub checkpoint_before: Option<u32>,
    /// Record the log-probability of every generated token and of this many
    /// most likely tokens at its position ([`Generation::logprobs`]; `None`: none).
    pub logprobs: Option<usize>,
}

impl GenerationConfig {
    /// Context needed to generate after a `prompt_len`-token prompt, capped at
    /// `limit` (any larger `max_new_tokens` means "up to the context"); fails
    /// when the prompt does not fit or leaves no room for new tokens.
    pub fn context_for(&self, prompt_len: usize, limit: usize) -> Result<usize> {
        if prompt_len.saturating_add(usize::from(self.max_new_tokens > 0)) > limit {
            bail!(Config, "prompt of {prompt_len} tokens exceeds the context of {limit}");
        }
        Ok(prompt_len.saturating_add(self.max_new_tokens).min(limit))
    }

    /// Whether `token` ends generation (end-of-text or another stop token).
    pub fn is_stop(&self, token: u32) -> bool {
        Some(token) == self.eos_id || self.stop_tokens.contains(&token)
    }

    /// Configuration that stops at `tokenizer`'s end-of-text token unless `ignore_eos`.
    pub fn for_tokenizer(max_new_tokens: usize, sampling: SamplingConfig, tokenizer: &dyn Tokenizer, ignore_eos: bool) -> Self {
        Self {
            max_new_tokens,
            sampling,
            eos_id: if ignore_eos { None } else { tokenizer.eos_id() },
            stop_tokens: Vec::new(),
            checkpoint_before: None,
            logprobs: None,
        }
    }
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 256,
            sampling: SamplingConfig::default(),
            eos_id: None,
            stop_tokens: Vec::new(),
            checkpoint_before: None,
            logprobs: None,
        }
    }
}

/// Why generation ended. Constrained output that was closed early to fit a
/// limit ([`Guide`](super::Guide)) ended by that limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    MaxTokens,
    StopToken,
    ContextFull,
    Callback,
    /// No token could follow in a constrained output that may not end yet
    /// (every one that could is banned).
    Unfinished,
}

impl StopReason {
    /// Whether the output ended before it was complete.
    pub fn is_cut_short(self) -> bool {
        matches!(self, Self::MaxTokens | Self::ContextFull | Self::Unfinished)
    }
}

/// Timing statistics (llama.cpp style).
#[derive(Debug, Clone, Default)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    /// Part of `prefill_secs` spent in the vision tower.
    pub vision_secs: f64,
    /// Forward passes of the model while decoding.
    pub decode_passes: usize,
    /// Tokens guessed by speculative decoding.
    pub draft_tokens: usize,
    /// Guessed tokens the model agreed with.
    pub accepted_tokens: usize,
    /// Part of `decode_secs` spent guessing.
    pub draft_secs: f64,
}

impl GenerationStats {
    pub fn prefill_tokens_per_sec(&self) -> f64 {
        per_second(self.prompt_tokens, self.prefill_secs)
    }

    pub fn decode_tokens_per_sec(&self) -> f64 {
        per_second(self.generated_tokens, self.decode_secs)
    }

    /// Share of guessed tokens that were accepted (0 without guesses).
    pub fn acceptance_rate(&self) -> f64 {
        if self.draft_tokens == 0 {
            0.0
        } else {
            self.accepted_tokens as f64 / self.draft_tokens as f64
        }
    }

    /// The sum of every count and time of `stats`, e.g. of the samples of
    /// [`Generator::sample_n`](super::Generator::sample_n), whose times add
    /// up to the time spent on all of them.
    pub fn total<'a>(stats: impl IntoIterator<Item = &'a GenerationStats>) -> Self {
        stats.into_iter().fold(Self::default(), |t, s| Self {
            prompt_tokens: t.prompt_tokens + s.prompt_tokens,
            generated_tokens: t.generated_tokens + s.generated_tokens,
            prefill_secs: t.prefill_secs + s.prefill_secs,
            decode_secs: t.decode_secs + s.decode_secs,
            vision_secs: t.vision_secs + s.vision_secs,
            decode_passes: t.decode_passes + s.decode_passes,
            draft_tokens: t.draft_tokens + s.draft_tokens,
            accepted_tokens: t.accepted_tokens + s.accepted_tokens,
            draft_secs: t.draft_secs + s.draft_secs,
        })
    }
}

/// Log-probability of a generated token under the model's distribution at
/// its position (the softmax of the logits, before temperature, penalties
/// and filters), with the most likely tokens there.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenLogprob {
    /// The generated token.
    pub token: u32,
    /// Its natural-log probability.
    pub logprob: f32,
    /// The most likely tokens with their log-probabilities, most likely first.
    pub top: Vec<(u32, f32)>,
}

impl TokenLogprob {
    /// `token` drawn from `logits`, with the `top` most likely tokens.
    pub fn of(logits: &[f32], token: u32, top: usize) -> Self {
        let lse = log_sum_exp(logits);
        let logprob = |t: u32| (t, logits[t as usize] - lse);
        let top = top.min(logits.len());
        let mut best = Vec::new();
        if top > 0 {
            // Most likely first; ties in token order.
            let by_logit = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]).then(a.cmp(b));
            best = (0..logits.len() as u32).collect();
            best.select_nth_unstable_by(top - 1, by_logit);
            best.truncate(top);
            best.sort_unstable_by(by_logit);
        }
        Self { token, logprob: logprob(token).1, top: best.into_iter().map(logprob).collect() }
    }
}

/// Result of [`Generator::generate`](super::Generator::generate).
#[derive(Debug, Clone)]
pub struct Generation {
    pub tokens: Vec<u32>,
    pub stop: StopReason,
    pub stats: GenerationStats,
    /// One per token of `tokens` when [`GenerationConfig::logprobs`] is set, else none.
    pub logprobs: Vec<TokenLogprob>,
}

/// Result of [`Generator::generate_text`](super::Generator::generate_text).
#[derive(Debug, Clone)]
pub struct TextGeneration {
    /// Generated text, truncated before the first stop string.
    pub text: String,
    pub generation: Generation,
}

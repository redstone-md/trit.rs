//! Speculative decoding: cheap guesses of the next tokens, checked by one
//! forward pass of the model over all of them.
//!
//! Decoding one token at a time reads every weight of the model per token,
//! so a large model on a small board is bound by memory bandwidth. A pass
//! over a few tokens reads the weights once, so every guess the model agrees
//! with is a token for little more than the price of one. Guesses come from
//! * prompt lookup: the continuation of the latest earlier occurrence of the
//!   context's last n-gram (no model; code editing, quoting and structured
//!   replies re-emit long spans of the prompt);
//! * a draft model: a small model with the same tokenizer decoding ahead of
//!   the target, greedily (or sampling, when the target samples freely);
//! * or instead the target's own multi-token prediction head
//!   ([`MtpDrafter`](super::MtpDrafter)), which guesses from the target's hidden states.
//!
//! Lookup is tried first; the draft model or head guesses where it finds
//! nothing (next to a draft model, lookup matches long n-grams only by
//! default, see [`SpeculationConfig::default_lookup_ngram`]).
//!
//! Verification ([`super::Generator`]) keeps the output distribution of
//! plain decoding: at each guessed position the target's token is chosen as
//! without speculation (sampler, repetition penalty over the history up to
//! that position, [`super::Guide`] constraint) and the guess is kept if it
//! is that token. This is speculative sampling for deterministic guesses
//! (`q` one-hot: keep `x` with probability `p(x)`, else draw from `p`
//! without `x`); guesses sampled from a draft distribution `q` are checked
//! with [`Sampler::verify`] (keep with probability `min(1, p(x)/q(x))`,
//! else draw from `normalize(max(0, p − q))`). Greedy output is the
//! plain greedy output, token for token.
//!
//! Rejected guesses are cut from the caches; recurrent (Gated DeltaNet)
//! layers return exactly through [`crate::models::KvCache::speculate`].

mod drafter;
mod lookup;

use super::guide::Closing;
use super::{Generator, Guide, PREFILL_CHUNK};
use crate::inference::sampler::{Sampler, SamplingConfig};
use crate::kernels::softmax::row_max;
use crate::tensor::Tensor;
use crate::tokenizer::Tokenizer;
use crate::{bail, Result};

pub(super) use drafter::Draft;
pub use drafter::Drafter;
use drafter::{DraftLength, Source};
use lookup::{admissible, lookup, LOOKUP_MAX_NGRAM};

/// Speculative decoding settings.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeculationConfig {
    /// Most tokens guessed per verification pass.
    pub max_draft: usize,
    /// Prompt lookup over n-grams of at least this many tokens (`None`: off).
    pub lookup: Option<usize>,
    /// Guess fewer tokens after rejections and more after full acceptance,
    /// with the target's prediction head only those it is confident of
    /// (else always up to `max_draft`).
    pub adaptive: bool,
}

impl SpeculationConfig {
    /// Default number of guessed tokens per pass.
    pub const DEFAULT_MAX_DRAFT: usize = 5;
    /// Default shortest n-gram of prompt lookup.
    pub const DEFAULT_LOOKUP_NGRAM: usize = 2;
    /// Default shortest n-gram of prompt lookup next to a draft model: a
    /// short match (`of the`, code punctuation) guesses worse than the
    /// draft model would in its place, a long one (a span of the prompt
    /// being rewritten) as well and for free.
    pub const DEFAULT_LOOKUP_NGRAM_WITH_DRAFT: usize = LOOKUP_MAX_NGRAM;

    /// Default shortest n-gram of prompt lookup next to `drafter`. The
    /// target's prediction head gains from short matches too (Bonsai-2.5-27B:
    /// more guesses accepted with 2-grams than with 8-grams, on code edits
    /// and on new code), so only a draft model raises it.
    pub fn default_lookup_ngram(drafter: Option<&Drafter<'_>>) -> usize {
        match drafter {
            Some(Drafter::Model(_)) => Self::DEFAULT_LOOKUP_NGRAM_WITH_DRAFT,
            _ => Self::DEFAULT_LOOKUP_NGRAM,
        }
    }
}

impl Default for SpeculationConfig {
    fn default() -> Self {
        Self { max_draft: Self::DEFAULT_MAX_DRAFT, lookup: None, adaptive: true }
    }
}

/// Probability that all guesses so far are right from which on another one of
/// the prediction head is checked. Checking it makes the pass longer by about
/// a third of what a token takes without, and the guess itself takes time; on
/// Qwen4-35B-A3B this was the best for explanations as well as for code.
const WORTH_CHECKING: f32 = 0.7;

/// The probability of the most likely token.
fn top_probability(logits: &[f32]) -> f32 {
    /// Logits this much smaller than the largest add nothing, and most are.
    const NEGLIGIBLE: f32 = 16.0;
    let max = row_max(logits);
    1.0 / logits.iter().map(|l| l - max).filter(|&l| l > -NEGLIGIBLE).map(f32::exp).sum::<f32>()
}

/// Fail unless `draft` spells every token like `target` (a draft model must
/// share the target's tokenizer). Tokens added past the end of one of them
/// (e.g. the audio tokens of Bonsai 2.5, absent from Bonsai 2) are allowed:
/// a guess is only ever kept where it is the target's own token.
pub fn check_same_vocabulary(target: &dyn Tokenizer, draft: &dyn Tokenizer) -> Result<()> {
    let n = target.vocab_size().min(draft.vocab_size());
    if let Some(id) = (0..n as u32).find(|&id| target.decode_bytes(&[id]) != draft.decode_bytes(&[id])) {
        bail!(Config, "the draft tokenizer spells token {id} differently");
    }
    if draft.eos_id() != target.eos_id() {
        bail!(Config, "the draft tokenizer has another end-of-text token");
    }
    Ok(())
}

/// Source of guesses of a [`Generator`] (see the module documentation).
pub struct Speculator<'m> {
    cfg: SpeculationConfig,
    /// Kept in step with the target's context.
    drafter: Option<Drafter<'m>>,
    /// Picks the drafter's guesses (see [`Speculator::prefill`]).
    sampler: Sampler,
    /// What the guide of its guesses remembers.
    closing: Closing,
    lookup_len: DraftLength,
    model_len: DraftLength,
    /// Source and length of the guesses being verified.
    pending: Option<(Source, usize)>,
}

impl<'m> Speculator<'m> {
    /// Guess with prompt lookup (if `cfg.lookup`) and with `drafter`.
    pub fn new(cfg: SpeculationConfig, drafter: Option<Drafter<'m>>) -> Result<Self> {
        if cfg.max_draft == 0 {
            bail!(Config, "speculative decoding needs at least one draft token per pass");
        }
        // A pass returns the logits of its last chunk only.
        if cfg.max_draft >= PREFILL_CHUNK {
            bail!(Config, "at most {} draft tokens per pass, not {}", PREFILL_CHUNK - 1, cfg.max_draft);
        }
        if cfg.lookup == Some(0) {
            bail!(Config, "prompt lookup needs n-grams of at least one token");
        }
        if cfg.lookup.is_none() && drafter.is_none() {
            bail!(Config, "speculative decoding needs a draft model, a prediction head or prompt lookup");
        }
        let len = DraftLength::new(cfg.max_draft);
        let greedy = SamplingConfig::greedy();
        let closing = Closing::new(&greedy);
        Ok(Self { cfg, drafter, sampler: Sampler::new(greedy), closing, lookup_len: len, model_len: len, pending: None })
    }

    pub fn config(&self) -> &SpeculationConfig {
        &self.cfg
    }

    pub fn drafter(&self) -> Option<&Drafter<'m>> {
        self.drafter.as_ref()
    }

    /// The generator over the draft model, if any.
    pub(super) fn draft(&self) -> Option<&Generator<'m>> {
        match &self.drafter {
            Some(Drafter::Model(d)) => Some(d),
            _ => None,
        }
    }

    pub(super) fn draft_mut(&mut self) -> Option<&mut Generator<'m>> {
        match &mut self.drafter {
            Some(Drafter::Model(d)) => Some(d),
            _ => None,
        }
    }

    /// Bytes of the drafter's cache.
    pub fn cache_bytes(&self) -> usize {
        self.drafter.as_ref().map_or(0, Drafter::cache_bytes)
    }

    pub(super) fn reset(&mut self) {
        if let Some(d) = &mut self.drafter {
            d.reset();
        }
        self.pending = None;
    }

    /// Take the target's final hidden states `hidden` (`[1, T, H]`) of the
    /// last `T` tokens of `prefix` followed by `fed` (no-op unless guessing
    /// with the target's prediction head).
    pub(super) fn observe(&mut self, prefix: &[u32], fed: &[u32], hidden: &Tensor) -> Result<()> {
        match &mut self.drafter {
            Some(Drafter::Mtp(m)) => m.observe(prefix, fed, hidden),
            _ => Ok(()),
        }
    }

    /// The target's context is cut back to `len` tokens, after which its
    /// hidden states may change although the tokens do not (no-op unless
    /// guessing with the target's prediction head).
    pub(super) fn forget_from(&mut self, len: usize) {
        if let Some(Drafter::Mtp(m)) = &mut self.drafter {
            m.forget_from(len);
        }
    }

    /// Start a generation over `history` (the prompt processed by the
    /// target): the drafter processes what it has not seen, a draft model
    /// keeping a checkpoint like the target's (`marker`, see
    /// [`super::GenerationConfig::checkpoint_before`]). Unguided guesses are
    /// drawn with the target's `sampling` (greedy when it is greedy).
    pub(super) fn prefill(&mut self, history: &[u32], marker: Option<u32>, sampling: &SamplingConfig) -> Result<()> {
        // A different stream than the target's, reproducible with its seed.
        self.sampler = Sampler::new(SamplingConfig { seed: sampling.seed.map(|s| s ^ 0x9e37_79b9_7f4a_7c15), ..sampling.clone() });
        self.closing = Closing::new(sampling);
        self.pending = None;
        match &mut self.drafter {
            Some(d) => d.prefill(history, marker),
            None => Ok(()),
        }
    }

    /// Up to `n` guesses of the tokens after `context`. Under `guide`, only
    /// tokens its constraint accepts in turn (`budget`: the target's token
    /// budget at the first guess). `accepted`: how many guesses of the
    /// previous round the target kept.
    pub(super) fn propose(
        &mut self,
        context: &[u32],
        n: usize,
        accepted: usize,
        guide: Option<&Guide<'_>>,
        budget: usize,
        is_stop: impl Fn(u32) -> bool,
    ) -> Result<Draft> {
        if let Some((source, proposed)) = self.pending.take().filter(|_| self.cfg.adaptive) {
            match source {
                Source::Lookup => self.lookup_len.update(proposed, accepted),
                Source::Model => self.model_len.update(proposed, accepted),
            }
        }
        let n = n.min(self.cfg.max_draft);
        let mut draft = Draft::default();
        if let Some(min) = self.cfg.lookup {
            let found = lookup(context, min, n.min(self.lookup_len.current));
            let take = admissible(found, guide, &is_stop);
            draft = Draft { tokens: found[..take].to_vec(), dists: None, source: Some(Source::Lookup) };
        }
        if draft.tokens.is_empty() {
            draft = self.decode_draft(context, n, guide, budget, &is_stop)?;
        }
        self.pending = draft.source.filter(|_| !draft.tokens.is_empty()).map(|s| (s, draft.tokens.len()));
        Ok(draft)
    }

    /// Up to `n` guesses of the drafter after `context`.
    fn decode_draft(
        &mut self,
        context: &[u32],
        n: usize,
        guide: Option<&Guide<'_>>,
        budget: usize,
        is_stop: &impl Fn(u32) -> bool,
    ) -> Result<Draft> {
        let Some(d) = self.drafter.as_mut() else { return Ok(Draft::default()) };
        let mut fork = guide.and_then(|g| Some((g.constraint.fork()?, g.tokenizer)));
        // A constraint makes sure of tokens the head is not confident of.
        let by_confidence = self.cfg.adaptive && fork.is_none() && matches!(d, Drafter::Mtp(_));
        let n = if by_confidence { n } else { n.min(self.model_len.current) };
        let Some((mut logits, n)) = d.start(context, n)? else { return Ok(Draft::default()) };
        let stochastic = fork.is_none() && !self.sampler.config().is_greedy();
        self.closing.cut = false;
        let mut greedy = Sampler::new(SamplingConfig { temperature: 0.0, ..self.sampler.config().clone() });
        // The context at each guess, for the repetition penalty.
        let mut seen = context.to_vec();
        let (mut tokens, mut dists) = (Vec::new(), Vec::new());
        let mut confident = 1.0;
        for i in 0..n {
            // How likely the best guess is, not the one drawn: leaving out
            // guesses for what they are would change the distribution.
            confident *= if by_confidence { top_probability(&logits) } else { 1.0 };
            if confident < WORTH_CHECKING {
                break;
            }
            let token = match &mut fork {
                Some((constraint, tokenizer)) => {
                    let mut g = Guide { constraint: constraint.as_mut(), tokenizer: *tokenizer };
                    match g.choose(&mut greedy, &logits, &seen, budget.saturating_sub(i).max(1), &mut self.closing, is_stop) {
                        Some(t) => t,
                        None => break,
                    }
                }
                None if stochastic => {
                    let (t, q) = self.sampler.sample_draft(&logits, &seen);
                    dists.push(q);
                    t
                }
                None => greedy.sample(&logits, &seen),
            };
            tokens.push(token);
            seen.push(token);
            if is_stop(token) || i + 1 == n {
                break;
            }
            logits = d.step(token)?;
        }
        Ok(Draft { tokens, dists: stochastic.then_some(dists), source: Some(Source::Model) })
    }
}

#[cfg(test)]
mod tests;

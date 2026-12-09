//! The models that guess tokens for a [`Speculator`](super::Speculator), and
//! the guesses of one round.

use crate::inference::mtp::MtpDrafter;
use crate::inference::sampler::Distribution;
use crate::inference::Generator;
use crate::Result;

/// Where guesses came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Source {
    Lookup,
    /// The [`Drafter`].
    Model,
}

/// Model guessing tokens for a [`Speculator`](super::Speculator).
pub enum Drafter<'m> {
    /// A generator over a small model with the target's tokenizer (see
    /// [`check_same_vocabulary`](super::check_same_vocabulary)) and room for the target's context, decoding ahead.
    Model(Generator<'m>),
    /// The target's multi-token prediction head.
    Mtp(MtpDrafter<'m>),
}

impl Drafter<'_> {
    pub(super) fn cache_bytes(&self) -> usize {
        match self {
            Self::Model(d) => d.cache_bytes(),
            Self::Mtp(m) => m.cache_bytes(),
        }
    }

    pub(super) fn reset(&mut self) {
        match self {
            Self::Model(d) => d.reset(),
            Self::Mtp(m) => m.reset(),
        }
    }

    /// Process the prompt `history` as far as it can ahead of guessing.
    pub(super) fn prefill(&mut self, history: &[u32], marker: Option<u32>) -> Result<()> {
        match self {
            // A draft model whose context is shorter than the target's
            // guesses only while the context fits it.
            Self::Model(d) if history.len() <= d.context_capacity() => {
                let keep = d.resume_from(history);
                d.feed_prompt(&history[keep..], marker).map(drop)
            }
            Self::Model(_) => Ok(()),
            Self::Mtp(m) => m.prefill(history),
        }
    }

    /// Logits for the token after `context` and how many of `n` guesses
    /// fit, or `None` where this drafter cannot guess.
    pub(super) fn start(&mut self, context: &[u32], n: usize) -> Result<Option<(Vec<f32>, usize)>> {
        match self {
            Self::Model(d) => {
                // The context and all guesses but the last go through the draft's cache.
                let n = n.min((d.context_capacity() + 1).saturating_sub(context.len()));
                if n == 0 {
                    return Ok(None);
                }
                let keep = d.resume_from(context);
                let logits = d.feed(&context[keep..])?;
                // The guesses leave the draft's cache again where the target rejects them.
                d.cache.speculate();
                Ok(Some((logits, n)))
            }
            Self::Mtp(m) => Ok(m.start(context)?.map(|logits| (logits, n))),
        }
    }

    /// Logits for the token after the guess `token`.
    pub(super) fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        match self {
            Self::Model(d) => Ok(d.extend(&[token], 1)?.pop().expect("logits of the last position")),
            Self::Mtp(m) => m.step(token),
        }
    }
}

/// Guessed tokens of one round.
#[derive(Debug, Default)]
pub(in crate::inference) struct Draft {
    pub tokens: Vec<u32>,
    /// Distribution each token was drawn from; `None` when chosen deterministically.
    pub dists: Option<Vec<Distribution>>,
    pub(super) source: Option<Source>,
}

/// Number of tokens to guess, following the acceptance of earlier rounds:
/// one more after a fully accepted round, one past the accepted tokens after
/// a rejection.
#[derive(Debug, Clone, Copy)]
pub(super) struct DraftLength {
    pub(super) current: usize,
    max: usize,
}

impl DraftLength {
    pub(super) fn new(max: usize) -> Self {
        Self { current: max, max }
    }

    pub(super) fn update(&mut self, proposed: usize, accepted: usize) {
        self.current = if accepted >= proposed { self.current + 1 } else { accepted + 1 }.clamp(1, self.max);
    }
}

//! One sample of a lockstep batch: its sampler, constraint, context and
//! outcome so far.

use super::super::decode::{Decoding, Step};
use super::super::{Constraint, Generation, GenerationStats, Guide, StopReason, TokenLogprob};
use crate::tokenizer::Tokenizer;
use crate::{Result, TritError};

/// What every sample's tokens must satisfy: `constraint`, of which each
/// sample gets a copy ([`Constraint::fork`]), reading tokens as spelled by
/// `tokenizer`.
#[derive(Clone, Copy)]
pub(super) struct GuideTemplate<'g> {
    pub constraint: &'g dyn Constraint,
    pub tokenizer: &'g dyn Tokenizer,
}

impl<'g> GuideTemplate<'g> {
    /// A copy for one sample, starting from the template's state.
    pub fn copy(&self) -> Result<OwnedGuide<'g>> {
        let constraint = self.constraint.fork().ok_or_else(|| TritError::config("the constraint cannot be copied for several samples"))?;
        Ok(OwnedGuide { constraint, tokenizer: self.tokenizer })
    }
}

/// The constraint of one sample.
pub(super) struct OwnedGuide<'g> {
    constraint: Box<dyn Constraint>,
    tokenizer: &'g dyn Tokenizer,
}

impl OwnedGuide<'_> {
    /// The guide to pass to a decoding step.
    pub fn guide(&mut self) -> Guide<'_> {
        Guide { constraint: self.constraint.as_mut(), tokenizer: self.tokenizer }
    }
}

/// One sample being decoded: it draws its tokens by the rules
/// [`Generator::generate_guided`](super::super::Generator::generate_guided)
/// follows ([`Decoding`]), from the same logits.
pub(super) struct Row<'g> {
    index: usize,
    decoding: Decoding<'g>,
    guide: Option<OwnedGuide<'g>>,
    /// The context: history and prompt, then the tokens fed after them.
    history: Vec<u32>,
    /// Logits of the next position.
    logits: Vec<f32>,
    stop: Option<StopReason>,
    /// Forward passes the row took part in, and its share of the decoding time.
    passes: usize,
    decode_secs: f64,
}

impl<'g> Row<'g> {
    /// Sample `index`, drawn by `decoding`, continuing `history` whose next-position logits are `logits`.
    pub fn new(index: usize, decoding: Decoding<'g>, history: Vec<u32>, logits: Vec<f32>, guide: Option<OwnedGuide<'g>>) -> Self {
        Self { index, decoding, guide, history, logits, stop: None, passes: 0, decode_secs: 0.0 }
    }

    /// Choose the next token, passing it to `on_token` unless it ends the
    /// sample, with the log-probabilities recorded so far. Returns it when
    /// it must be fed (the sample goes on), `None` once the sample ended.
    pub fn step(&mut self, on_token: &mut impl FnMut(usize, u32, &[TokenLogprob]) -> bool) -> Option<u32> {
        let index = self.index;
        let mut guide = self.guide.as_mut().map(OwnedGuide::guide);
        match self.decoding.step(&self.logits, &self.history, guide.as_mut(), None, &mut |t, logprobs| on_token(index, t, logprobs)) {
            Step::Ended(stop) => self.end(stop),
            Step::Stopped(_) => self.end(StopReason::StopToken),
            Step::Drawn { more: false, .. } => self.end(StopReason::Callback),
            Step::Drawn { token, .. } => {
                self.history.push(token);
                // Decoding would end before the next token: its logits are not needed.
                match self.decoding.limit(self.history.len()) {
                    Some(stop) => self.end(stop),
                    None => Some(token),
                }
            }
        }
    }

    fn end(&mut self, stop: StopReason) -> Option<u32> {
        self.stop = Some(stop);
        None
    }

    /// Take the logits after the token fed last.
    pub fn fed(&mut self, logits: &[f32]) {
        self.logits.copy_from_slice(logits);
        self.passes += 1;
    }

    /// Add the row's share of an iteration's time.
    pub fn spent(&mut self, secs: f64) {
        self.decode_secs += secs;
    }

    /// The outcome, with the statistics of the prompt's processing (`prefill`).
    pub fn finish(self, prefill: GenerationStats) -> Generation {
        let stats = GenerationStats { decode_secs: self.decode_secs, decode_passes: self.passes, ..prefill };
        self.decoding.finish(self.stop.expect("rows are finished once they end"), stats)
    }
}

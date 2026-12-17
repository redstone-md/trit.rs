//! One sample of a lockstep batch (its sampler, context and outcome so
//! far) and the copy of a constraint it follows.

use super::super::decode::{Decoding, Draw, Step};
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
/// follows ([`Decoding`]), from the same logits. Its constraint, which may
/// not be sent to another thread, is kept beside it, so that unconstrained
/// rows can draw on several threads at once.
pub(super) struct Row<'g> {
    index: usize,
    decoding: Decoding<'g>,
    /// The context: history and prompt, then the tokens fed after them.
    history: Vec<u32>,
    /// Logits of the next position.
    logits: Vec<f32>,
    /// What [`Row::draw`] drew, until [`Row::deliver`] passes it on.
    drawn: Option<Draw>,
    stop: Option<StopReason>,
    /// Forward passes the row took part in, and its share of the decoding time.
    passes: usize,
    decode_secs: f64,
}

impl<'g> Row<'g> {
    /// Sample `index`, drawn by `decoding`, continuing `history` whose next-position logits are `logits`.
    pub fn new(index: usize, decoding: Decoding<'g>, history: Vec<u32>, logits: Vec<f32>) -> Self {
        Self { index, decoding, history, logits, drawn: None, stop: None, passes: 0, decode_secs: 0.0 }
    }

    /// Whether the sample goes on.
    pub fn going(&self) -> bool {
        self.stop.is_none()
    }

    /// Draw the next token without a constraint; [`Row::deliver`] passes it on.
    pub fn draw(&mut self) {
        self.drawn = Some(self.decoding.draw(&self.logits, &self.history, None, None));
    }

    /// Draw the next token as `guide` chooses it and [deliver](Row::deliver) it.
    pub fn step(&mut self, guide: &mut Guide<'_>, on_token: &mut impl FnMut(usize, u32, &[TokenLogprob]) -> bool) -> Option<u32> {
        self.drawn = Some(self.decoding.draw(&self.logits, &self.history, Some(guide), None));
        self.deliver(on_token)
    }

    /// Pass the token drawn on to `on_token` unless it ends the sample, with
    /// the log-probabilities recorded so far. Returns it when it must be fed
    /// (the sample goes on), `None` once the sample ended.
    pub fn deliver(&mut self, on_token: &mut impl FnMut(usize, u32, &[TokenLogprob]) -> bool) -> Option<u32> {
        let (index, drawn) = (self.index, self.drawn.take().expect("a token drawn before it is delivered"));
        match self.decoding.pass_on(drawn, &mut |t, logprobs| on_token(index, t, logprobs)) {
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

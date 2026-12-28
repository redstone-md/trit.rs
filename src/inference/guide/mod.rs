//! Constrained sampling of a [`Generator`](super::Generator).

mod spelling;

pub(super) use spelling::Spelling;

use super::{Constraint, Sampler, SamplingConfig};
use crate::tokenizer::Tokenizer;

/// Tokens refused because the output could not be completed after them, before
/// the completion is written instead: each one takes a look at a whole
/// completion, which may be long.
const MOST_REFUSED: usize = 64;

/// Constrained sampling: every token must satisfy `constraint`, which
/// reads the tokens' bytes as spelled by `tokenizer`.
///
/// End-of-turn tokens are allowed only where the constraint may end, tokens
/// without text never. While the constraint's [`Constraint::completion`] can
/// be written without the tokens that the sampler's logit biases ban, only
/// tokens after which that still holds are drawn. If the completion after the
/// token drawn does not fit in the token budget (`max_new_tokens` or the
/// context), the token is given up for one after which it does, or for the
/// next one of the completion once only that fits: e.g. JSON output is always
/// closed. Where the constraint does not allow the completion as it is (it
/// may hold a stop string), it still tells the room that is needed.
///
/// The completion is the constraint's shortest one, bans or not. A ban on a
/// text it needs therefore also rules out what leads there: without `0`, no
/// integer that the schema leaves optional is started. Where the output
/// itself leads there (a required integer), it is held to the constraint
/// alone, and may stay open.
pub struct Guide<'a> {
    pub constraint: &'a mut dyn Constraint,
    pub tokenizer: &'a dyn Tokenizer,
}

/// What guides remember of one sequence.
pub(super) struct Closing {
    spelling: Spelling,
    /// Only the budget ruled out a token that would have come otherwise.
    pub cut: bool,
}

impl Closing {
    /// For a sequence drawn with `sampling`.
    pub fn new(sampling: &SamplingConfig) -> Self {
        Self { spelling: Spelling::new(sampling), cut: false }
    }
}

impl Guide<'_> {
    /// Choose the next token (and advance the constraint past it), `budget`
    /// tokens being left for it and those after it, in the sequence of
    /// `closing`. `None`: no token may come next.
    pub(super) fn choose(
        &mut self,
        sampler: &mut Sampler,
        logits: &[f32],
        history: &[u32],
        budget: usize,
        closing: &mut Closing,
        is_stop: impl Fn(u32) -> bool,
    ) -> Option<u32> {
        self.constraint.fill_with(closing.spelling.filler(self.tokenizer));
        let (constraint, tokenizer) = (&*self.constraint, self.tokenizer);
        let Closing { spelling, cut } = closing;
        let allows = |t: u32| match is_stop(t) {
            true => constraint.can_end(),
            false => {
                let bytes = tokenizer.decode_bytes(&[t]);
                !bytes.is_empty() && constraint.allows(&bytes)
            }
        };
        // Whether the output can be completed after `t`, within `room` tokens
        // (an end-of-turn token included).
        let closes = |spelling: &mut Spelling, t: u32, room: usize| {
            is_stop(t) || constraint.completion_after(&tokenizer.decode_bytes(&[t])).is_some_and(|c| spelling.fits(tokenizer, &c, room))
        };
        let token = match constraint.completion().filter(|c| spelling.fits(tokenizer, c, usize::MAX)) {
            // An unknown completion must not mask every token.
            None => sampler.sample_where(logits, history, allows)?,
            Some(completion) => {
                let next = spelling.first(tokenizer, &completion).filter(|&t| allows(t));
                // Only the completion still fits.
                let due = next.filter(|_| !spelling.fits(tokenizer, &completion, budget - 1));
                let mut draw = |spelling: &mut Spelling, room: usize| {
                    let mut refused = 0;
                    let drawn = sampler.sample_where(logits, history, |t| {
                        // (Not avoided where the completion is spelled with it.)
                        let breaks_off = || next != Some(t) && constraint.breaks_off(&tokenizer.decode_bytes(&[t]));
                        if refused == MOST_REFUSED || !allows(t) || breaks_off() {
                            return false;
                        }
                        let closes = closes(spelling, t, room);
                        refused += usize::from(!closes);
                        closes
                    });
                    drawn.or(next)
                };
                match due {
                    Some(next) if *cut => next,
                    _ => {
                        // What comes with a budget without end.
                        let wanted = draw(spelling, usize::MAX)?;
                        if due == Some(wanted) || closes(spelling, wanted, budget - 1) {
                            wanted
                        } else {
                            *cut = true;
                            due.or_else(|| draw(spelling, budget - 1))?
                        }
                    }
                }
            }
        };
        if !is_stop(token) {
            self.constraint.advance(&self.tokenizer.decode_bytes(&[token]));
        }
        Some(token)
    }
}

#[cfg(test)]
mod tests;

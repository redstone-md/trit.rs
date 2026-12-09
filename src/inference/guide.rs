//! Constrained sampling of a [`Generator`](super::Generator).

use super::{Constraint, Sampler};
use crate::tokenizer::Tokenizer;

/// Constrained sampling: every token must satisfy `constraint`, which
/// reads the tokens' bytes as spelled by `tokenizer`.
///
/// End-of-turn tokens are allowed only where the constraint may end, tokens
/// without text never. Near the end of the token budget (`max_new_tokens`
/// or the context) only tokens after which the constraint's
/// [`Constraint::completion`] still fits are allowed, and once it barely
/// fits it is written out, so that e.g. JSON output is always closed.
pub struct Guide<'a> {
    pub constraint: &'a mut dyn Constraint,
    pub tokenizer: &'a dyn Tokenizer,
}

/// Remaining-token budget below which a [`Guide`] checks whether it must close the output.
const CLOSE_CHECK_BUDGET: usize = 256;

impl Guide<'_> {
    /// Choose the next token (and advance the constraint past it).
    pub(super) fn choose(
        &mut self,
        sampler: &mut Sampler,
        logits: &[f32],
        history: &[u32],
        budget: usize,
        is_stop: impl Fn(u32) -> bool,
    ) -> Option<u32> {
        // Near the end, every token must leave room to complete the output
        // (counting a byte per token, which is never too few).
        let tight = budget <= CLOSE_CHECK_BUDGET;
        let token = match self.closing_token(budget) {
            Some(t) => t,
            None => {
                let (constraint, tokenizer) = (&*self.constraint, self.tokenizer);
                sampler.sample_where(logits, history, |t| {
                    if is_stop(t) {
                        return constraint.can_end();
                    }
                    let bytes = tokenizer.decode_bytes(&[t]);
                    !bytes.is_empty()
                        && constraint.allows(&bytes)
                        && (!tight || constraint.completion_after(&bytes).is_some_and(|c| c.len() + 2 <= budget))
                })?
            }
        };
        if !is_stop(token) {
            self.constraint.advance(&self.tokenizer.decode_bytes(&[token]));
        }
        Some(token)
    }

    /// The first token of the completion when only it (and an end-of-turn
    /// token) still fit in `budget`.
    fn closing_token(&self, budget: usize) -> Option<u32> {
        if budget > CLOSE_CHECK_BUDGET {
            return None;
        }
        let completion = self.constraint.completion().filter(|c| !c.is_empty() && budget <= c.len() + 1)?;
        let first = *self.tokenizer.encode(std::str::from_utf8(&completion).ok()?).first()?;
        self.constraint.allows(&self.tokenizer.decode_bytes(&[first])).then_some(first)
    }
}

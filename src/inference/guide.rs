//! Constrained sampling of a [`Generator`](super::Generator).

use super::{Constraint, Sampler};
use crate::tokenizer::Tokenizer;

/// Constrained sampling: every token must satisfy `constraint`, which
/// reads the tokens' bytes as spelled by `tokenizer`.
///
/// End-of-turn tokens are allowed only where the constraint may end, tokens
/// without text never. Near the end of the token budget (`max_new_tokens`
/// or the context) only tokens after which the constraint's
/// [`Constraint::completion`] still fits (in tokens, as the tokenizer
/// spells it) are allowed, and once it barely fits it is written out, so
/// that e.g. JSON output is always closed.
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
        // (counting a byte per token, which is never too few), if the
        // constraint knows how to: an unknown completion must not mask every token.
        let completion = if budget <= CLOSE_CHECK_BUDGET { self.constraint.completion() } else { None };
        let tight = completion.is_some();
        let token = match completion.and_then(|c| self.closing_token(&c, budget)) {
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
                        && (!tight || constraint.completion_after(&bytes).is_some_and(|c| fits(tokenizer, &c, budget - 1)))
                })?
            }
        };
        if !is_stop(token) {
            self.constraint.advance(&self.tokenizer.decode_bytes(&[token]));
        }
        Some(token)
    }

    /// The first token of `completion` when only it (and an end-of-turn
    /// token) still fit in `budget`.
    fn closing_token(&self, completion: &[u8], budget: usize) -> Option<u32> {
        if completion.is_empty() || budget > completion.len() + 1 {
            return None;
        }
        let tokens = self.tokenizer.encode(std::str::from_utf8(completion).ok()?);
        let first = *tokens.first().filter(|_| budget <= tokens.len() + 1)?;
        self.constraint.allows(&self.tokenizer.decode_bytes(&[first])).then_some(first)
    }
}

/// Whether `completion` and an end-of-turn token fit in `budget` tokens.
fn fits(tokenizer: &dyn Tokenizer, completion: &[u8], budget: usize) -> bool {
    // Counting a byte per token first (never too few) spares most encodings.
    completion.len() < budget || std::str::from_utf8(completion).is_ok_and(|c| tokenizer.encode(c).len() < budget)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::SamplingConfig;

    const TAIL: &[u8] = b"</answer>";

    /// Any number of `x`, then [`TAIL`].
    #[derive(Clone)]
    struct XsThenTail {
        written: usize,
    }

    impl XsThenTail {
        fn feed(&mut self, bytes: &[u8]) -> bool {
            bytes.iter().all(|&b| match self.written {
                0 if b == b'x' => true,
                n if n < TAIL.len() && TAIL[n] == b => {
                    self.written += 1;
                    true
                }
                _ => false,
            })
        }
    }

    impl Constraint for XsThenTail {
        fn allows(&self, bytes: &[u8]) -> bool {
            self.clone().feed(bytes)
        }
        fn advance(&mut self, bytes: &[u8]) {
            self.feed(bytes);
        }
        fn can_end(&self) -> bool {
            self.written == TAIL.len()
        }
        fn completion(&self) -> Option<Vec<u8>> {
            Some(TAIL[self.written..].to_vec())
        }
        fn completion_after(&self, bytes: &[u8]) -> Option<Vec<u8>> {
            let mut c = self.clone();
            c.feed(bytes).then(|| c.completion()).flatten()
        }
    }

    /// Token 0 is `x`, 1 the whole [`TAIL`], 2 the end of turn, `3 + b` byte `b`.
    struct Words;

    impl Tokenizer for Words {
        fn encode(&self, text: &str) -> Vec<u32> {
            match text.as_bytes() {
                t if t == TAIL => vec![1],
                t => t.iter().map(|&b| if b == b'x' { 0 } else { 3 + u32::from(b) }).collect(),
            }
        }
        fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
            ids.iter()
                .flat_map(|&t| match t {
                    0 => b"x".to_vec(),
                    1 => TAIL.to_vec(),
                    2 => Vec::new(),
                    b => vec![(b - 3) as u8],
                })
                .collect()
        }
        fn vocab_size(&self) -> usize {
            3 + 256
        }
        fn eos_id(&self) -> Option<u32> {
            Some(2)
        }
    }

    #[test]
    fn the_completion_is_counted_in_tokens() {
        // The model wants `x`; the 9-byte tail is a single token.
        let mut logits = vec![0.0; Words.vocab_size()];
        logits[0] = 10.0;
        let choose = |budget: usize| {
            let mut constraint = XsThenTail { written: 0 };
            let mut guide = Guide { constraint: &mut constraint, tokenizer: &Words };
            guide.choose(&mut Sampler::new(SamplingConfig::greedy()), &logits, &[], budget, |t| t == 2)
        };
        // Room for `x`, the tail and the end of turn: the model's choice stands
        // (counting the tail as 9 tokens closed it at once).
        assert_eq!(choose(3), Some(0));
        assert_eq!(choose(200), Some(0));
        // Only the tail and the end of turn fit: it is written.
        assert_eq!(choose(2), Some(1));
        assert_eq!(choose(1), Some(1));
    }
}

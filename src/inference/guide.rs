//! Constrained sampling of a [`Generator`](super::Generator).

use std::collections::HashSet;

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
/// that e.g. JSON output is always closed. Tokens that the sampler's logit
/// biases ban are not used for that: their text is spelled character by
/// character, and an output that cannot be closed without them stays open.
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
        let banned = sampler.banned();
        let spelling = Spelling { tokenizer: self.tokenizer, banned: &banned };
        let completion = if budget <= CLOSE_CHECK_BUDGET { self.constraint.completion() } else { None };
        let completion = completion.filter(|c| spelling.fits(c, usize::MAX));
        let tight = completion.is_some();
        let token = match completion.and_then(|c| self.closing_token(&spelling, &c, budget)) {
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
                        && (!tight || constraint.completion_after(&bytes).is_some_and(|c| spelling.fits(&c, budget - 1)))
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
    fn closing_token(&self, spelling: &Spelling<'_>, completion: &[u8], budget: usize) -> Option<u32> {
        if completion.is_empty() || budget > completion.len() + 1 {
            return None;
        }
        let tokens = spelling.tokens(std::str::from_utf8(completion).ok()?)?;
        let first = *tokens.first().filter(|_| budget <= tokens.len() + 1)?;
        self.constraint.allows(&self.tokenizer.decode_bytes(&[first])).then_some(first)
    }
}

/// Writes text without the banned tokens.
struct Spelling<'a> {
    tokenizer: &'a dyn Tokenizer,
    banned: &'a HashSet<u32>,
}

impl Spelling<'_> {
    /// `text` as the tokenizer spells it, but character by character where
    /// it would take a banned token; `None` if that takes one too.
    fn tokens(&self, text: &str) -> Option<Vec<u32>> {
        let tokens = self.tokenizer.encode(text);
        if !tokens.iter().any(|t| self.banned.contains(t)) {
            return Some(tokens);
        }
        let mut spelled = Vec::new();
        for token in tokens {
            if !self.banned.contains(&token) {
                spelled.push(token);
                continue;
            }
            let bytes = self.tokenizer.decode_bytes(&[token]);
            for c in std::str::from_utf8(&bytes).ok()?.chars() {
                spelled.extend(self.tokenizer.encode(c.encode_utf8(&mut [0; 4])));
            }
        }
        (!spelled.iter().any(|t| self.banned.contains(t))).then_some(spelled)
    }

    /// Whether `completion` can be written and fits in `budget` tokens with
    /// an end-of-turn token.
    fn fits(&self, completion: &[u8], budget: usize) -> bool {
        // Counting a byte per token first (never too few) spares most encodings.
        let short = completion.len() < budget;
        if short && self.banned.is_empty() {
            return true;
        }
        // A completion from inside a character has no spelling to look at.
        std::str::from_utf8(completion).map_or(short, |c| self.tokens(c).is_some_and(|t| t.len() < budget))
    }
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

    #[test]
    fn the_completion_is_written_without_banned_tokens() {
        // The model wants the banned tokens most, then `x`.
        let run = |banned: &[u32], budget: usize| {
            let mut logits = vec![0.0; Words.vocab_size()];
            logits[0] = 10.0;
            banned.iter().for_each(|&t| logits[t as usize] = 20.0);
            let logit_bias = banned.iter().map(|&t| (t, -100.0)).collect();
            let mut sampler = Sampler::new(SamplingConfig { logit_bias, ..SamplingConfig::greedy() });
            let mut constraint = XsThenTail { written: 0 };
            let mut guide = Guide { constraint: &mut constraint, tokenizer: &Words };
            let tokens: Vec<u32> = (1..=budget).rev().map_while(|b| guide.choose(&mut sampler, &logits, &[], b, |t| t == 2)).collect();
            assert!(!tokens.iter().any(|t| banned.contains(t)), "{tokens:?}");
            String::from_utf8(Words.decode_bytes(&tokens)).unwrap()
        };
        // The tail as one token, and byte by byte, which needs room for 9.
        assert_eq!(run(&[], 12), "x".repeat(10) + "</answer>");
        assert_eq!(run(&[1], 12), "xx</answer>");
        assert_eq!(run(&[1], 300), "x".repeat(290) + "</answer>");
        // Without `<` the tail cannot be written: the text goes on to the limit.
        assert_eq!(run(&[1, 3 + u32::from(b'<')], 12), "x".repeat(12));
    }
}

//! Prompt lookup and the admissibility of guessed tokens.

use crate::inference::Guide;

/// Longest n-gram prompt lookup tries to match.
pub(super) const LOOKUP_MAX_NGRAM: usize = 8;

/// The continuation (at most `n` tokens) of the latest earlier occurrence of
/// the longest suffix of `context` that has one, trying suffixes of
/// [`LOOKUP_MAX_NGRAM`] (or `min`, if longer) down to `min` tokens.
pub(super) fn lookup(context: &[u32], min: usize, n: usize) -> &[u32] {
    let len = context.len();
    for size in (min..=LOOKUP_MAX_NGRAM.max(min).min(len.saturating_sub(1))).rev() {
        let suffix = &context[len - size..];
        // Every earlier occurrence is followed by at least one token.
        if let Some(start) = (0..len - size).rev().find(|&i| &context[i..i + size] == suffix) {
            return &context[start + size..(start + size + n).min(len)];
        }
    }
    &[]
}

/// How many leading `tokens` can be guessed: up to the first end-of-turn
/// token (included where the constraint of `guide` may end), and under
/// `guide` only tokens its constraint accepts in turn.
pub(super) fn admissible(tokens: &[u32], guide: Option<&Guide<'_>>, is_stop: &impl Fn(u32) -> bool) -> usize {
    let mut constraint = guide.and_then(|g| Some((g.constraint.fork()?, g.tokenizer)));
    for (i, &t) in tokens.iter().enumerate() {
        if is_stop(t) {
            return i + constraint.as_ref().is_none_or(|(c, _)| c.can_end()) as usize;
        }
        if let Some((c, tokenizer)) = &mut constraint {
            let bytes = tokenizer.decode_bytes(&[t]);
            if bytes.is_empty() || !c.allows(&bytes) {
                return i;
            }
            c.advance(&bytes);
        }
    }
    tokens.len()
}

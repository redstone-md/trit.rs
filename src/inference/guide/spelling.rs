//! Writing the end of a constrained output without the banned tokens.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use super::super::grammar::FILLER;
use super::super::SamplingConfig;
use crate::tokenizer::Tokenizer;

/// Length up to which a part of a text reaches as far back as it can, in bytes.
const PART: usize = 64;
/// Longest part, in bytes: a text without a place to split it (see
/// [`splits`]) for longer than that is split anywhere.
const LONGEST_PART: usize = 512;
/// Longest token looked for in the place of a banned one, in bytes.
const LONGEST_PIECE: usize = 32;

/// Spells text without the tokens that logit biases ban.
///
/// A text is spelled part by part (see [`parts`]), and the spelling of every
/// part is kept: a long completion hardly changes from token to token.
pub(in crate::inference) struct Spelling {
    banned: HashSet<u32>,
    /// The tokens of the parts seen so far (`None`: they need a banned one).
    parts: HashMap<String, Option<Vec<u32>>>,
    /// The tokens not banned, by their text.
    pieces: OnceLock<HashMap<Vec<u8>, u32>>,
    filler: OnceLock<u8>,
}

impl Spelling {
    /// Without the tokens that `sampling` bans.
    pub fn new(sampling: &SamplingConfig) -> Self {
        Self { banned: sampling.banned().collect(), parts: HashMap::new(), pieces: OnceLock::new(), filler: OnceLock::new() }
    }

    /// A character that can be written, for [`fill_with`](super::Constraint::fill_with):
    /// [`FILLER`] if that is one, or if none is.
    pub fn filler(&self, tokenizer: &dyn Tokenizer) -> u8 {
        *self.filler.get_or_init(|| {
            let mut fillers = [FILLER].into_iter().chain(b'a'..=b'z').chain(b' '..=b'~').filter(|b| !matches!(b, b'"' | b'\\'));
            fillers.find(|&b| self.spell(tokenizer, char::from(b).encode_utf8(&mut [0; 4])).is_some()).unwrap_or(FILLER)
        })
    }

    /// Whether `text` can be written in fewer than `room` tokens, i.e. with
    /// an end-of-turn token after it.
    pub fn fits(&mut self, tokenizer: &dyn Tokenizer, text: &[u8], room: usize) -> bool {
        // A token has at least a byte: most texts need no spelling.
        (self.banned.is_empty() && text.len() < room) || self.count(tokenizer, text).is_some_and(|n| n < room)
    }

    /// How many tokens write `text`; `None` if that takes a banned one. The
    /// model may do with fewer: this is how the tokenizer spells the text,
    /// which has the least tokens only within the text of a banned one. It is
    /// [`Spelling::whole`], but for a token or so at every place where a long
    /// text had to be split anywhere.
    pub fn count(&mut self, tokenizer: &dyn Tokenizer, text: &[u8]) -> Option<usize> {
        // The rest of a character that was begun takes at most a token a byte.
        let begun = text.iter().take_while(|&&b| b & 0xC0 == 0x80).count();
        if !self.banned.is_empty() {
            self.respell(tokenizer, &text[..begun])?;
        }
        let text = std::str::from_utf8(&text[begun..]).ok()?;
        parts(text).try_fold(begun, |sum, part| Some(sum + self.part(tokenizer, part)?.len()))
    }

    /// [`Spelling::count`] of a text spelled at once, which takes a look at
    /// all of it every time.
    pub fn whole(&self, tokenizer: &dyn Tokenizer, text: &[u8]) -> Option<usize> {
        Some(self.spell(tokenizer, std::str::from_utf8(text).ok()?)?.len())
    }

    /// The first token of `text`, unless that starts within a character.
    pub fn first(&mut self, tokenizer: &dyn Tokenizer, text: &[u8]) -> Option<u32> {
        let text = std::str::from_utf8(text).ok()?;
        let mut end = parts(text).last()?.len();
        if end < text.len() && !splits(text, end) {
            // The token may reach over the end of the part.
            end = boundary(text, text.len().min(end + LONGEST_PART));
        }
        self.part(tokenizer, &text[..end])?.first().copied()
    }

    /// The tokens of a part.
    fn part(&mut self, tokenizer: &dyn Tokenizer, part: &str) -> Option<&[u32]> {
        if !self.parts.contains_key(part) {
            self.parts.insert(part.to_string(), self.spell(tokenizer, part));
        }
        self.parts[part].as_deref()
    }

    /// `text` as the tokenizer spells it, but with others where it would take
    /// a banned token: those of its text, or else of all of `text`, as a
    /// token there is may also hold the text around the banned one (`{"`
    /// without `{`). `None` if there are none.
    fn spell(&self, tokenizer: &dyn Tokenizer, text: &str) -> Option<Vec<u32>> {
        let mut spelled = Vec::new();
        for token in tokenizer.encode(text) {
            if !self.banned.contains(&token) {
                spelled.push(token);
            } else if let Some(others) = self.respell(tokenizer, &tokenizer.decode_bytes(&[token])) {
                spelled.extend(others);
            } else {
                return self.respell(tokenizer, text.as_bytes());
            }
        }
        Some(spelled)
    }

    /// The fewest tokens not banned that write `bytes`.
    fn respell(&self, tokenizer: &dyn Tokenizer, bytes: &[u8]) -> Option<Vec<u32>> {
        if bytes.is_empty() {
            return Some(Vec::new());
        }
        let pieces = self.pieces.get_or_init(|| {
            let mut pieces = HashMap::with_capacity(tokenizer.vocab_size());
            for token in (0..tokenizer.vocab_size() as u32).filter(|t| !self.banned.contains(t)) {
                let bytes = tokenizer.decode_bytes(&[token]);
                if (1..=LONGEST_PIECE).contains(&bytes.len()) {
                    pieces.entry(bytes).or_insert(token);
                }
            }
            pieces
        });
        // For every length, the fewest tokens that write as many bytes: how
        // many, the last one and where that starts.
        let mut best = vec![Some((0, 0, 0))];
        for end in 1..=bytes.len() {
            let spellings = (end.saturating_sub(LONGEST_PIECE)..end).filter_map(|start| {
                let (before, ..) = best[start]?;
                Some((before + 1, *pieces.get(&bytes[start..end])?, start))
            });
            let shortest = spellings.min_by_key(|(count, ..)| *count);
            best.push(shortest);
        }
        let mut spelled = Vec::new();
        let mut end = bytes.len();
        while end > 0 {
            let (_, token, start) = best[end]?;
            spelled.push(token);
            end = start;
        }
        spelled.reverse();
        Some(spelled)
    }
}

/// The parts of `text`, last one first. Each one starts where the text
/// [`splits`], so that the parts take no more tokens than the whole text: as
/// far back as [`PART`] allows, else at the next such place before that, else
/// (after [`LONGEST_PART`] bytes) at any character. Where a part starts
/// depends on the text around it alone: writing the first tokens of a text
/// leaves the other parts as they are.
fn parts(text: &str) -> impl Iterator<Item = &str> {
    let mut end = text.len();
    std::iter::from_fn(move || {
        let last = end.checked_sub(1)?;
        let (near, far) = (end.saturating_sub(PART), end.saturating_sub(LONGEST_PART));
        let starts = |&at: &usize| at == 0 || splits(text, at);
        let start = (near..=last).find(starts).or_else(|| (far..near).rev().find(starts));
        let start = start.unwrap_or_else(|| boundary(text, far));
        let part = &text[start..end];
        end = start;
        Some(part)
    })
}

/// Whether tokenizers split `text` at `at` (within it) too: there a letter or
/// digit is followed by something else, but for what the tags that may be one
/// token are made of, e.g. `<tool_call>`.
fn splits(text: &str, at: usize) -> bool {
    text.is_char_boundary(at)
        && text[at..].starts_with(|c: char| !c.is_alphanumeric() && !matches!(c, '<' | '>' | '|' | '_'))
        && text[..at].ends_with(char::is_alphanumeric)
}

/// The first character boundary of `text` from `at` on.
fn boundary(text: &str, at: usize) -> usize {
    (at..text.len()).find(|&at| text.is_char_boundary(at)).unwrap_or(text.len())
}

//! Where the generated tokens of a reply lie in its text, and which of them
//! a response lists: those that spell the parts of the text it shows, all
//! at once or chunk by chunk as the reply streams.

use std::ops::Range;

use super::logprobs::SpelledToken;

/// Bytes of the U+FFFD that stands for an invalid sequence in decoded text.
const REPLACEMENT_LEN: usize = char::REPLACEMENT_CHARACTER.len_utf8();

/// Where tokens spelled one after another lie in the text decoded from
/// their bytes, as the text of a reply is: as [`String::from_utf8_lossy`]
/// decodes them, every invalid sequence becoming one U+FFFD, so that a token
/// may take more room in the text than it has bytes.
///
/// A token spans the characters its bytes are part of (a character split
/// between tokens belongs to each). A token without bytes, or whose bytes
/// only start a character still incomplete, is empty, where that character
/// starts.
#[derive(Debug, Clone, Default)]
pub struct TokenSpans {
    spans: Vec<Range<usize>>,
    /// End of the characters complete so far.
    end: usize,
    /// Bytes of a character not complete yet, each with its token.
    open: Vec<(u8, usize)>,
    /// Tokens before this one have their first character.
    started: usize,
}

impl TokenSpans {
    /// Spans of tokens whose text starts at `start`.
    pub fn new(start: usize) -> Self {
        Self { end: start, ..Self::default() }
    }

    /// Add the tokens of `tokens`, the tokens so far, that were not added yet.
    pub fn extend(&mut self, tokens: &[SpelledToken]) {
        for token in &tokens[self.spans.len().min(tokens.len())..] {
            self.push(&token.bytes);
        }
    }

    /// The span of every token added.
    pub fn spans(&self) -> &[Range<usize>] {
        &self.spans
    }

    /// Add the next token, spelled by `bytes`.
    fn push(&mut self, bytes: &[u8]) {
        let token = self.spans.len();
        self.spans.push(self.end..self.end);
        let mut pending = std::mem::take(&mut self.open);
        pending.extend(bytes.iter().map(|&b| (b, token)));
        let raw: Vec<u8> = pending.iter().map(|&(b, _)| b).collect();
        let mut at = 0;
        let mut chunks = raw.utf8_chunks().peekable();
        while let Some(chunk) = chunks.next() {
            for c in chunk.valid().chars() {
                self.close(&pending[at..at + c.len_utf8()], c.len_utf8());
                at += c.len_utf8();
            }
            let invalid = chunk.invalid();
            // Only the last sequence can be a character the next bytes complete.
            if chunks.peek().is_none() && std::str::from_utf8(invalid).is_err_and(|e| e.error_len().is_none()) {
                self.open = pending[at..].to_vec();
            } else if !invalid.is_empty() {
                self.close(&pending[at..at + invalid.len()], REPLACEMENT_LEN);
                at += invalid.len();
            }
        }
    }

    /// The bytes `of` (each with its token) make the next character, `len` bytes of the text.
    fn close(&mut self, of: &[(u8, usize)], len: usize) {
        let char = self.end..self.end + len;
        for &(_, token) in of {
            if token < self.started {
                self.spans[token].end = char.end;
            } else {
                self.spans[token] = char.clone();
                self.started = token + 1;
            }
        }
        self.end = char.end;
    }
}

/// Whether a token spanning `span` spells part of `shown`, where a token
/// that takes no room in the text counts for the character at its place.
fn overlaps(span: &Range<usize>, shown: &Range<usize>) -> bool {
    span.start < shown.end && shown.start < span.end.max(span.start + 1)
}

/// A token a response lists, and where its text starts in the reply.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Listed<'t> {
    pub token: &'t SpelledToken,
    pub at: usize,
}

/// The generated tokens of a reply listed, in order and each once, for the
/// parts of its text a response shows: the tokens that spell any of them,
/// a token cut by the end of a part listed whole.
#[derive(Debug, Clone, Default)]
pub struct TokenListing {
    spans: TokenSpans,
    /// Tokens before this one were listed or passed over.
    next: usize,
}

impl TokenListing {
    /// A listing of tokens whose text starts at `start` of the reply's text.
    pub fn new(start: usize) -> Self {
        Self { spans: TokenSpans::new(start), next: 0 }
    }

    /// The tokens of `tokens`, the tokens so far, that were not listed yet
    /// and spell any of the byte ranges `shown` of the reply's text (in order).
    pub fn list<'t>(&mut self, tokens: &'t [SpelledToken], shown: &[Range<usize>]) -> Vec<Listed<'t>> {
        self.spans.extend(tokens);
        let spans = self.spans.spans();
        // Spans only move on: no token past the end of the last range spells any.
        let end = shown.iter().map(|r| r.end).max().unwrap_or(0);
        let listed: Vec<usize> = (self.next..tokens.len().min(spans.len()))
            .take_while(|&i| spans[i].start < end)
            .filter(|&i| shown.iter().any(|r| overlaps(&spans[i], r)))
            .collect();
        if let Some(&last) = listed.last() {
            self.next = last + 1;
        }
        listed.into_iter().map(|i| Listed { token: &tokens[i], at: spans[i].start }).collect()
    }
}

/// A reply streamed in pieces, whose generated tokens are listed for the
/// parts of the pieces that chunks show, as they come: each token once,
/// with the first chunk that shows part of its text.
#[derive(Debug, Clone, Default)]
pub struct StreamedReply {
    /// The text of the reply so far.
    text: String,
    /// The tokens listed, once the generated text started.
    listing: Option<TokenListing>,
}

impl StreamedReply {
    /// Add `piece` to the text, a piece of the generated text if
    /// `generated` (else of a start of the reply given before), returning
    /// its byte range in the text.
    pub fn push(&mut self, piece: &str, generated: bool) -> Range<usize> {
        let start = self.text.len();
        if generated {
            self.generated_from(start);
        }
        self.text.push_str(piece);
        start..self.text.len()
    }

    /// The generated text starts at byte `from`, unless a piece of it came before.
    pub fn generated_from(&mut self, from: usize) {
        self.listing.get_or_insert_with(|| TokenListing::new(from));
    }

    /// The text of the reply so far.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The tokens, out of `tokens`, the generated tokens so far when their
    /// log-probabilities are asked for, that were not listed yet and spell
    /// part of the byte range `shown` of the text.
    pub fn list<'t>(&mut self, tokens: Option<&'t [SpelledToken]>, shown: Range<usize>) -> Option<Vec<Listed<'t>>> {
        let tokens = tokens?;
        Some(match &mut self.listing {
            Some(listing) if !shown.is_empty() => listing.list(tokens, std::slice::from_ref(&shown)),
            _ => Vec::new(),
        })
    }
}

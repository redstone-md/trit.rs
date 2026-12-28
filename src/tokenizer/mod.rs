//! Tokenizers: character-level, byte-level BPE (trainable) and HuggingFace
//! `tokenizer.json` byte-level BPE (GPT-2, Qwen2/3, Llama 3).

mod bpe;
mod char_level;
mod hf;
mod words;

use std::path::Path;

use serde::{Deserialize, Serialize};

pub use bpe::BpeTokenizer;
pub use char_level::CharTokenizer;
pub use hf::HfBpeTokenizer;
pub(crate) use hf::Pattern;

use crate::{Result, TritError};

/// End-of-text marker shared by all tokenizers.
pub const EOS_TOKEN: &str = "<|endoftext|>";

/// Text ↔ token id conversion.
pub trait Tokenizer: Send + Sync {
    fn encode(&self, text: &str) -> Vec<u32>;

    /// Raw bytes of the tokens (may end inside a UTF-8 sequence).
    fn decode_bytes(&self, ids: &[u32]) -> Vec<u8>;

    fn vocab_size(&self) -> usize;

    fn eos_id(&self) -> Option<u32>;

    /// Id of a special (added) token such as `<|im_end|>`, if the tokenizer has one.
    fn token_id(&self, _token: &str) -> Option<u32> {
        None
    }

    /// The model's chat template (Jinja source), if it came with the tokenizer.
    fn chat_template(&self) -> Option<&str> {
        None
    }

    fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    /// Encode a generation prompt; an empty prompt starts from end-of-text.
    fn encode_prompt(&self, text: &str) -> Result<Vec<u32>> {
        let ids = self.encode(text);
        if !ids.is_empty() {
            return Ok(ids);
        }
        self.eos_id().map(|e| vec![e]).ok_or_else(|| TritError::config("empty prompt and the tokenizer has no end-of-text token"))
    }
}

/// Serialisable tokenizer of any supported kind.
#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum AnyTokenizer {
    Char(CharTokenizer),
    Bpe(BpeTokenizer),
    Hf(HfBpeTokenizer),
}

macro_rules! dispatch {
    ($self:ident, $t:ident => $e:expr) => {
        match $self {
            AnyTokenizer::Char($t) => $e,
            AnyTokenizer::Bpe($t) => $e,
            AnyTokenizer::Hf($t) => $e,
        }
    };
}

impl Tokenizer for AnyTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        dispatch!(self, t => t.encode(text))
    }

    fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        dispatch!(self, t => t.decode_bytes(ids))
    }

    fn vocab_size(&self) -> usize {
        dispatch!(self, t => t.vocab_size())
    }

    fn eos_id(&self) -> Option<u32> {
        dispatch!(self, t => t.eos_id())
    }

    fn chat_template(&self) -> Option<&str> {
        match self {
            Self::Hf(t) => t.chat_template(),
            _ => None,
        }
    }

    fn token_id(&self, token: &str) -> Option<u32> {
        dispatch!(self, t => t.token_id(token))
    }
}

impl AnyTokenizer {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Char(_) => "char",
            Self::Bpe(_) => "bpe",
            Self::Hf(_) => "hf",
        }
    }

    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }

    /// Parse the crate's own format or a HuggingFace `tokenizer.json`.
    pub fn from_json(json: &str) -> Result<Self> {
        if HfBpeTokenizer::is_tokenizer_json(json) {
            return HfBpeTokenizer::from_tokenizer_json(json).map(Self::Hf);
        }
        Ok(serde_json::from_str(json)?)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        std::fs::write(path, self.to_json()?)?;
        Ok(())
    }

    /// Load a tokenizer file in either format accepted by [`Self::from_json`].
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        Self::from_json(&crate::storage::read_text(path)?).map_err(|e| e.at(path))
    }
}

impl From<CharTokenizer> for AnyTokenizer {
    fn from(t: CharTokenizer) -> Self {
        Self::Char(t)
    }
}

impl From<BpeTokenizer> for AnyTokenizer {
    fn from(t: BpeTokenizer) -> Self {
        Self::Bpe(t)
    }
}

impl From<HfBpeTokenizer> for AnyTokenizer {
    fn from(t: HfBpeTokenizer) -> Self {
        Self::Hf(t)
    }
}

/// Incremental decoder that only emits complete UTF-8 characters, for
/// streaming generated tokens to a terminal.
#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add the bytes of new tokens and return the printable prefix: the
    /// complete characters, with a U+FFFD for each invalid sequence as
    /// [`String::from_utf8_lossy`] writes it. An incomplete character at
    /// the end is kept until more bytes arrive.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let (mut out, mut tail) = (String::new(), 0);
        let mut chunks = self.pending.utf8_chunks().peekable();
        while let Some(chunk) = chunks.next() {
            out.push_str(chunk.valid());
            let invalid = chunk.invalid();
            // Only the last chunk can end in a character the next bytes complete.
            if chunks.peek().is_none() && std::str::from_utf8(invalid).is_err_and(|e| e.error_len().is_none()) {
                tail = invalid.len();
            } else if !invalid.is_empty() {
                out.push(char::REPLACEMENT_CHARACTER);
            }
        }
        self.pending.drain(..self.pending.len() - tail);
        out
    }

    /// Flush whatever is left (lossily).
    pub fn finish(&mut self) -> String {
        String::from_utf8_lossy(&std::mem::take(&mut self.pending)).into_owned()
    }
}

/// Decoded generation text that ends at the first of several stop strings.
///
/// Text that could still turn out to be the start of a stop string is held
/// back from [`StopText::printable`], so streamed output never shows it.
pub struct StopText {
    decoder: StreamDecoder,
    text: String,
    stops: Vec<String>,
    stopped: bool,
}

/// Length of the longest suffix of `text` that is a proper prefix of `tag`
/// (it starts and ends at character boundaries of both).
pub(crate) fn partial_suffix(text: &str, tag: &str) -> usize {
    let (text, tag) = (text.as_bytes(), tag.as_bytes());
    (1..tag.len().min(text.len() + 1)).rev().find(|&n| text.ends_with(&tag[..n])).unwrap_or(0)
}

impl StopText {
    pub fn new(stops: Vec<String>) -> Self {
        Self { decoder: StreamDecoder::new(), text: String::new(), stops, stopped: false }
    }

    /// Append token bytes; returns `true` once a stop string was found (the
    /// text is then truncated before it).
    pub fn push(&mut self, bytes: &[u8]) -> bool {
        let piece = self.decoder.push(bytes);
        self.append(&piece)
    }

    /// Flush the decoder and return the final text.
    pub fn finish(&mut self) -> &str {
        let rest = self.decoder.finish();
        self.append(&rest);
        &self.text
    }

    /// End of the text that can no longer be part of a stop string: all of
    /// it but the longest end that some stop string starts with. It never
    /// moves back, as a later such end starts within the present one or after it.
    fn stable_end(&self) -> usize {
        self.text.len() - self.stops.iter().map(|s| partial_suffix(&self.text, s)).max().unwrap_or(0)
    }

    fn append(&mut self, piece: &str) -> bool {
        if self.stopped {
            return true;
        }
        // Earlier text was already searched; a new match can only start where
        // the text so far ends in the start of a stop string, or after it.
        let from = self.stable_end();
        self.text.push_str(piece);
        if let Some(pos) = self.stops.iter().filter_map(|s| self.text[from..].find(s.as_str())).min() {
            self.text.truncate(from + pos);
            self.stopped = true;
        }
        self.stopped
    }

    /// Length of the prefix that can no longer change.
    pub fn printable(&self) -> usize {
        if self.stopped {
            self.text.len()
        } else {
            self.stable_end()
        }
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn stopped(&self) -> bool {
        self.stopped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_decoder_waits_for_full_chars() {
        let mut d = StreamDecoder::new();
        let bytes = "ж!".as_bytes();
        assert_eq!(d.push(&bytes[..1]), "");
        assert_eq!(d.push(&bytes[1..]), "ж!");
        assert_eq!(d.finish(), "");
        // A character split after an invalid byte survives.
        assert_eq!(d.push(&[0xFF, 0xE2, 0x82]), "\u{FFFD}");
        assert_eq!(d.push(&[0xAC]), "€");
        assert_eq!(d.finish(), "");
    }

    #[test]
    fn stream_decoder_matches_lossy_decoding_in_any_pieces() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        let pieces: [&[u8]; 9] = [
            b"a",
            "\u{e9}".as_bytes(),
            "\u{20ac}".as_bytes(),
            "\u{1f600}".as_bytes(),
            &[0xFF],
            &[0x80],
            &[0xE2, 0x82],
            &[0xF0, 0x9F],
            &[0xED, 0xA0, 0x80],
        ];
        for _ in 0..500 {
            let bytes: Vec<u8> = (0..rng.gen_range(0..12)).flat_map(|_| pieces[rng.gen_range(0..pieces.len())].iter().copied()).collect();
            let (mut d, mut st, mut out, mut i) = (StreamDecoder::new(), StopText::new(Vec::new()), String::new(), 0);
            while i < bytes.len() {
                let n = rng.gen_range(1..=4).min(bytes.len() - i);
                out += &d.push(&bytes[i..i + n]);
                st.push(&bytes[i..i + n]);
                i += n;
            }
            out += &d.finish();
            let want = String::from_utf8_lossy(&bytes);
            assert_eq!(out, want, "{bytes:x?}");
            assert_eq!(st.finish(), want, "{bytes:x?}");
        }
    }

    #[test]
    fn stop_text_truncates_and_holds_back() {
        let mut st = StopText::new(vec!["\nUser".into()]);
        assert!(!st.push(b"hello\nUs"));
        assert_eq!(&st.text()[..st.printable()], "hello");
        assert!(st.push(b"er: hi"));
        assert_eq!(st.text(), "hello");
        assert_eq!(st.printable(), 5);
        let mut plain = StopText::new(Vec::new());
        plain.push("é".as_bytes());
        assert_eq!(plain.finish(), "é");
        // Text that starts no stop string is not delayed, however long they are.
        let mut st = StopText::new(vec!["<|im_end|>".into(), "x".repeat(85)]);
        assert!(!st.push(b"hello <|im"));
        assert_eq!(st.printable(), 6);
        assert!(!st.push(b"age|> "));
        assert_eq!(st.printable(), st.text().len());
    }

    /// Whatever the pieces, the text ends before the first complete stop
    /// string, and only a possible start of one is held back meanwhile.
    #[test]
    fn stop_strings_are_found_at_every_split() {
        let stops = ["é€\u{1f600}", "€€€!", "aab", "ab ab c"];
        let texts = ["x é€\u{1f600} y", "€€€€€! z", "é€é€\u{1f600}", "aaaab", "ab ab ab c", "é€ and €€€ and aa"];
        for text in texts {
            let bytes = text.as_bytes();
            // The stop string that is complete first, the longest of those.
            let end = (0..=text.len()).find_map(|e| stops.iter().filter_map(|s| Some(text.get(..e)?.strip_suffix(s)?.len())).min());
            let want = &text[..end.unwrap_or(text.len())];
            for (i, j) in (0..=bytes.len()).flat_map(|i| (i..=bytes.len()).map(move |j| (i, j))) {
                let mut st = StopText::new(stops.map(String::from).to_vec());
                let mut shown = 0;
                for piece in [&bytes[..i], &bytes[i..j], &bytes[j..]] {
                    st.push(piece);
                    let held = &st.text()[st.printable()..];
                    assert!(held.is_empty() || (!st.stopped() && stops.iter().any(|s| s.starts_with(held))), "{text:?} {i} {j}: {held:?}");
                    assert!(st.printable() >= shown, "{text:?} {i} {j}: printed text was taken back");
                    shown = st.printable();
                    assert!(want.starts_with(&st.text()[..shown]), "{text:?} {i} {j}: {:?}", st.text());
                }
                assert_eq!(st.finish(), want, "{text:?} split at {i} and {j}");
            }
        }
    }

    #[test]
    fn any_tokenizer_json_roundtrip() {
        let t: AnyTokenizer = CharTokenizer::from_text("abc").into();
        let back = AnyTokenizer::from_json(&t.to_json().unwrap()).unwrap();
        assert_eq!(back.kind(), "char");
        assert_eq!(back.encode("cab"), t.encode("cab"));
    }

    #[test]
    fn any_tokenizer_finds_its_end_of_text_token() {
        let text = "the cat sat on the mat";
        for t in [AnyTokenizer::from(CharTokenizer::from_text(text)), BpeTokenizer::train([text], 270, 1).into()] {
            let eos = t.eos_id();
            assert!(eos.is_some());
            assert_eq!(t.token_id(EOS_TOKEN), eos, "{}", t.kind());
            assert_eq!(t.encode(EOS_TOKEN), vec![eos.unwrap()]);
        }
    }
}

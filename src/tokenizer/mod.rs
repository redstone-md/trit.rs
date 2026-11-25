//! Tokenizers: character-level and byte-level BPE (trainable).

mod bpe;
mod char_level;

use std::path::Path;

use serde::{Deserialize, Serialize};

pub use bpe::BpeTokenizer;
pub use char_level::CharTokenizer;

use crate::Result;

/// End-of-text marker shared by all tokenizers.
pub const EOS_TOKEN: &str = "<|endoftext|>";

/// Text ↔ token id conversion.
pub trait Tokenizer: Send + Sync {
    fn encode(&self, text: &str) -> Vec<u32>;

    /// Raw bytes of the tokens (may end inside a UTF-8 sequence).
    fn decode_bytes(&self, ids: &[u32]) -> Vec<u8>;

    fn vocab_size(&self) -> usize;

    fn eos_id(&self) -> Option<u32>;

    fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }
}

/// Serialisable tokenizer of any supported kind.
#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum AnyTokenizer {
    Char(CharTokenizer),
    Bpe(BpeTokenizer),
}

macro_rules! dispatch {
    ($self:ident, $t:ident => $e:expr) => {
        match $self {
            AnyTokenizer::Char($t) => $e,
            AnyTokenizer::Bpe($t) => $e,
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
}

impl AnyTokenizer {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Char(_) => "char",
            Self::Bpe(_) => "bpe",
        }
    }

    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }

    pub fn from_json(json: &str) -> Result<Self> {
        Ok(serde_json::from_str(json)?)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        std::fs::write(path, self.to_json()?)?;
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_json(&std::fs::read_to_string(path)?)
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

    /// Add the bytes of new tokens and return the printable prefix.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let out = s.to_string();
                self.pending.clear();
                out
            }
            Err(e) if e.error_len().is_none() => {
                let valid = e.valid_up_to();
                let out = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
                self.pending.drain(..valid);
                out
            }
            Err(_) => {
                let out = String::from_utf8_lossy(&self.pending).into_owned();
                self.pending.clear();
                out
            }
        }
    }

    /// Flush whatever is left (lossily).
    pub fn finish(&mut self) -> String {
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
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
    }

    #[test]
    fn any_tokenizer_json_roundtrip() {
        let t: AnyTokenizer = CharTokenizer::from_text("abc").into();
        let back = AnyTokenizer::from_json(&t.to_json().unwrap()).unwrap();
        assert_eq!(back.kind(), "char");
        assert_eq!(back.encode("cab"), t.encode("cab"));
    }
}

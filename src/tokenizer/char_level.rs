//! Character-level tokenizer.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use super::{Tokenizer, EOS_TOKEN};

const UNK_TOKEN: &str = "<unk>";

#[derive(Serialize, Deserialize)]
struct CharData {
    chars: String,
}

/// One token per Unicode scalar value seen in the training text, plus `<unk>`
/// (id 0) and `<|endoftext|>` (id 1).
#[derive(Clone)]
pub struct CharTokenizer {
    chars: Vec<char>,
    index: HashMap<char, u32>,
}

impl Serialize for CharTokenizer {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        CharData { chars: self.chars.iter().collect() }.serialize(s)
    }
}

impl<'de> Deserialize<'de> for CharTokenizer {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let data = CharData::deserialize(d)?;
        Ok(Self::from_chars(data.chars.chars()))
    }
}

impl CharTokenizer {
    const SPECIALS: usize = 2;

    /// Vocabulary of all distinct characters in `text`.
    pub fn from_text(text: &str) -> Self {
        Self::from_chars(text.chars())
    }

    fn from_chars(chars: impl Iterator<Item = char>) -> Self {
        let mut chars: Vec<char> = chars.collect();
        chars.sort_unstable();
        chars.dedup();
        let index = chars.iter().enumerate().map(|(i, &c)| (c, (i + Self::SPECIALS) as u32)).collect();
        Self { chars, index }
    }
}

impl Tokenizer for CharTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len());
        let mut rest = text;
        while !rest.is_empty() {
            if let Some(tail) = rest.strip_prefix(EOS_TOKEN) {
                out.push(1);
                rest = tail;
                continue;
            }
            let c = rest.chars().next().expect("non-empty");
            out.push(self.index.get(&c).copied().unwrap_or(0));
            rest = &rest[c.len_utf8()..];
        }
        out
    }

    fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut s = String::new();
        for &id in ids {
            match id as usize {
                0 => s.push_str(UNK_TOKEN),
                1 => s.push_str(EOS_TOKEN),
                i => {
                    if let Some(c) = self.chars.get(i - Self::SPECIALS) {
                        s.push(*c);
                    }
                }
            }
        }
        s.into_bytes()
    }

    fn vocab_size(&self) -> usize {
        self.chars.len() + Self::SPECIALS
    }

    fn eos_id(&self) -> Option<u32> {
        Some(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_unknowns() {
        let t = CharTokenizer::from_text("привет, world");
        let ids = t.encode("world, привет");
        assert_eq!(t.decode(&ids), "world, привет");
        assert_eq!(t.encode("z"), vec![0]);
        assert_eq!(t.encode(EOS_TOKEN), vec![1]);
        assert_eq!(t.vocab_size(), 13 + 2);
    }
}

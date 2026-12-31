//! HuggingFace `tokenizer.json` byte-level BPE tokenizers (GPT-2, Qwen2/3,
//! Llama 3, ...), encoding exactly like the `tokenizers` library:
//!
//! 1. added tokens are cut out of the text first (leftmost-longest match;
//!    tokens with `normalized: false` before the others, as `tokenizers` does);
//! 2. the remaining text is split by the pre-tokenizer regex (see [`split`]);
//! 3. each piece is mapped to byte-level symbols and merged by BPE, always
//!    merging the adjacent pair of lowest rank, the leftmost one on ties.
//!
//! Not implemented: Unicode normalisation (an `NFC` normaliser is accepted and
//! skipped, since text is normally already NFC), post-processors (no BOS/EOS
//! is added) and added tokens with `lstrip`, `rstrip` or `single_word`.
//! Decoding always inverts the byte-level mapping.

mod byte_level;
mod engine;
mod falcon;
mod parse;
mod split;
#[cfg(test)]
mod tests;
mod unicode;

use std::collections::HashMap;
use std::fmt::Display;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use self::engine::{Core, Segment};
use self::parse::{Probe, TokenizerFile};
pub(crate) use self::split::Pattern;
use super::words::{encode_words, WordCache};
use super::{Tokenizer, EOS_TOKEN};
use crate::{Result, TritError};

/// Largest token id accepted (guards against absurd allocations).
const MAX_ID: u32 = 1 << 24;

type Pair = (u32, u32);

/// A token matched verbatim in the input before pre-tokenisation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct AddedToken {
    content: String,
    id: u32,
    #[serde(default)]
    special: bool,
    /// Matched in a second pass, after the tokens with `normalized: false`.
    #[serde(default)]
    normalized: bool,
}

/// Serialised form: everything needed to rebuild the tokenizer.
#[derive(Clone, Serialize, Deserialize)]
struct Spec {
    /// Byte-level token strings indexed by id (`None` for unused ids).
    vocab: Vec<Option<String>>,
    /// Merged pairs of token ids, by rank.
    merges: Vec<Pair>,
    added_tokens: Vec<AddedToken>,
    pre_tokenizer: Pattern,
    /// Words found in the vocabulary skip the merges.
    #[serde(default)]
    ignore_merges: bool,
    eos: Option<u32>,
    /// The model's chat template (Jinja source), if it came with the tokenizer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    chat_template: Option<String>,
}

fn format_err(msg: impl Display) -> TritError {
    TritError::format(format!("tokenizer.json: {msg}"))
}

fn unsupported(what: impl Display) -> TritError {
    format_err(format_args!("unsupported {what}"))
}

fn check_id(id: u32) -> Result<u32> {
    if id < MAX_ID {
        Ok(id)
    } else {
        Err(format_err(format_args!("token id {id} is too large")))
    }
}
/// Byte-level BPE tokenizer loaded from a HuggingFace `tokenizer.json`.
#[derive(Clone)]
pub struct HfBpeTokenizer {
    core: Arc<Core>,
    cache: WordCache,
}

impl Serialize for HfBpeTokenizer {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        self.core.spec.serialize(s)
    }
}

impl<'de> Deserialize<'de> for HfBpeTokenizer {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        Self::from_spec(Spec::deserialize(d)?).map_err(serde::de::Error::custom)
    }
}

impl HfBpeTokenizer {
    fn from_spec(spec: Spec) -> Result<Self> {
        Ok(Self { core: Arc::new(Core::new(spec)?), cache: WordCache::default() })
    }

    /// Build from the parts a GGUF file carries: byte-level token strings in
    /// id order, merges as `"left right"` strings in rank order (`ignore_merges`:
    /// not needed for words that are tokens), the special tokens and the
    /// pre-tokeniser pattern.
    pub(crate) fn from_parts(
        vocab: Vec<String>,
        merges: &[String],
        added_tokens: Vec<(String, u32)>,
        pre_tokenizer: Pattern,
        ignore_merges: bool,
        eos: Option<u32>,
    ) -> Result<Self> {
        let ids: HashMap<&str, u32> = vocab.iter().enumerate().map(|(i, t)| (t.as_str(), i as u32)).collect();
        let merges = merges
            .iter()
            .enumerate()
            .map(|(rank, m)| {
                let (l, r) = m.split_once(' ').ok_or_else(|| format_err(format_args!("merge {rank} '{m}': expected 'left right'")))?;
                let err = || format_err(format_args!("merge {rank} '{m}': token missing from the vocabulary"));
                Ok((*ids.get(l).ok_or_else(err)?, *ids.get(r).ok_or_else(err)?))
            })
            .collect::<Result<Vec<Pair>>>()?;
        let vocab = vocab.into_iter().map(Some).collect();
        let added_tokens =
            added_tokens.into_iter().map(|(content, id)| AddedToken { content, id, special: true, normalized: false }).collect();
        Self::from_spec(Spec { vocab, merges, added_tokens, pre_tokenizer, ignore_merges, eos, chat_template: None })
    }

    /// Whether `json` looks like a HuggingFace `tokenizer.json` (it has a
    /// top-level `model` object).
    pub fn is_tokenizer_json(json: &str) -> bool {
        serde_json::from_str::<Probe>(json).is_ok_and(|p| p.model.is_some())
    }

    /// Load a `tokenizer.json` with a byte-level BPE model. The end-of-text
    /// token defaults to `<|endoftext|>` when present.
    pub fn from_tokenizer_json(json: &str) -> Result<Self> {
        let probe: Probe = serde_json::from_str(json)?;
        match probe.model.ok_or_else(|| format_err("no 'model'"))?.kind.as_deref() {
            None | Some("BPE") => {}
            Some(other) => return Err(unsupported(format_args!("model type {other}"))),
        }
        let file: TokenizerFile = serde_json::from_str(json)?;
        let tok = Self::from_spec(file.into_spec()?)?;
        let eos = tok.token_id(EOS_TOKEN);
        Ok(tok.with_eos(eos))
    }

    /// Use `eos` as the end-of-text token (e.g. `<|im_end|>` for chat models).
    pub fn with_eos(mut self, eos: Option<u32>) -> Self {
        Arc::make_mut(&mut self.core).spec.eos = eos;
        self
    }

    /// Keep the model's chat template (Jinja source) with the tokenizer.
    pub fn with_chat_template(mut self, template: Option<String>) -> Self {
        Arc::make_mut(&mut self.core).spec.chat_template = template;
        self
    }

    fn encode_text(&self, text: &str) -> Vec<u32> {
        let pieces: Vec<&str> = self.core.spec.pre_tokenizer.split(text).collect();
        encode_words(&pieces, |w| self.cache.get_or_encode(w, |w| self.core.encode_piece(w)))
    }
}

impl Tokenizer for HfBpeTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for segment in self.core.segments(text) {
            match segment {
                Segment::Text(t) => out.extend(self.encode_text(t)),
                Segment::Added(id) => out.push(id),
            }
        }
        out
    }

    fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        ids.iter().filter_map(|&id| self.core.bytes.get(id as usize)).flatten().copied().collect()
    }

    fn vocab_size(&self) -> usize {
        self.core.bytes.len()
    }

    fn eos_id(&self) -> Option<u32> {
        self.core.spec.eos
    }

    fn chat_template(&self) -> Option<&str> {
        self.core.spec.chat_template.as_deref()
    }

    /// Id of an added token (e.g. `<|im_start|>`) or of a vocabulary entry
    /// spelling exactly `token`.
    fn token_id(&self, token: &str) -> Option<u32> {
        self.core
            .spec
            .added_tokens
            .iter()
            .find(|t| t.content == token)
            .map(|t| t.id)
            .or_else(|| self.core.ids.get(&byte_level::encode(token.as_bytes())).copied())
    }
}

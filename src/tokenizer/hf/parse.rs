//! `tokenizer.json` parsing into a [`Spec`].

use std::collections::HashMap;

use serde::Deserialize;
use serde_json::Value;

use super::falcon;
use super::split::Pattern;
use super::{check_id, format_err, unsupported, AddedToken, Pair, Spec};
use crate::Result;

/// Just enough of a `tokenizer.json` to recognise it and its model type.
#[derive(Deserialize)]
pub(super) struct Probe {
    pub(super) model: Option<ModelKind>,
}

#[derive(Deserialize)]
pub(super) struct ModelKind {
    #[serde(rename = "type")]
    pub(super) kind: Option<String>,
}

#[derive(Deserialize)]
pub(super) struct TokenizerFile {
    model: BpeModel,
    #[serde(default)]
    added_tokens: Vec<AddedTokenEntry>,
    #[serde(default)]
    normalizer: Value,
    #[serde(default)]
    pre_tokenizer: Value,
}

#[derive(Deserialize)]
struct BpeModel {
    vocab: HashMap<String, u32>,
    merges: Vec<Merge>,
    #[serde(default)]
    dropout: Option<f32>,
    #[serde(default)]
    continuing_subword_prefix: Option<String>,
    #[serde(default)]
    end_of_word_suffix: Option<String>,
    #[serde(default)]
    byte_fallback: bool,
    #[serde(default)]
    ignore_merges: bool,
}

/// A merge, as `"a b"` (older files) or `["a", "b"]`.
#[derive(Deserialize)]
#[serde(untagged)]
enum Merge {
    Line(String),
    Pair(String, String),
}

#[derive(Deserialize)]
struct AddedTokenEntry {
    #[serde(flatten)]
    token: AddedToken,
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
}

impl TokenizerFile {
    pub(super) fn into_spec(self) -> Result<Spec> {
        check_normalizer(&self.normalizer)?;
        let pre_tokenizer = parse_pre_tokenizer(&self.pre_tokenizer)?;
        let added_tokens = self.added_tokens.into_iter().map(AddedTokenEntry::into_token).collect::<Result<_>>()?;
        let ignore_merges = self.model.ignore_merges;
        let (vocab, merges) = self.model.into_tables()?;
        Ok(Spec { vocab, merges, added_tokens, pre_tokenizer, ignore_merges, eos: None, chat_template: None })
    }
}

impl BpeModel {
    fn check(&self) -> Result<()> {
        let affix = |a: &Option<String>| a.as_deref().is_some_and(|s| !s.is_empty());
        if self.dropout.is_some_and(|p| p > 0.0) {
            return Err(unsupported("BPE dropout"));
        }
        if self.byte_fallback || affix(&self.continuing_subword_prefix) || affix(&self.end_of_word_suffix) {
            return Err(unsupported("BPE options (byte_fallback / subword prefix / word suffix): only byte-level BPE is supported"));
        }
        Ok(())
    }

    /// Vocabulary indexed by id and merges as id pairs.
    fn into_tables(self) -> Result<(Vec<Option<String>>, Vec<Pair>)> {
        self.check()?;
        let mut vocab = Vec::new();
        for (token, &id) in &self.vocab {
            let i = check_id(id)? as usize;
            if i >= vocab.len() {
                vocab.resize(i + 1, None);
            }
            if vocab[i].replace(token.clone()).is_some() {
                return Err(format_err(format_args!("duplicate vocabulary id {id}")));
            }
        }
        let id = |t: &str| self.vocab.get(t).copied().ok_or_else(|| format_err(format_args!("merge token '{t}' is not in the vocabulary")));
        let mut merges = Vec::with_capacity(self.merges.len());
        for m in &self.merges {
            let (a, b) = match m {
                Merge::Pair(a, b) => (a.as_str(), b.as_str()),
                Merge::Line(l) if l.starts_with("#version") => continue,
                Merge::Line(l) => {
                    l.split_once(' ').filter(|(_, b)| !b.contains(' ')).ok_or_else(|| format_err(format_args!("bad merge '{l}'")))?
                }
            };
            merges.push((id(a)?, id(b)?));
        }
        Ok((vocab, merges))
    }
}

impl AddedTokenEntry {
    fn into_token(self) -> Result<AddedToken> {
        if self.single_word || self.lstrip || self.rstrip {
            return Err(unsupported(format_args!("added token options (single_word / lstrip / rstrip) of '{}'", self.token.content)));
        }
        Ok(self.token)
    }
}

fn check_normalizer(v: &Value) -> Result<()> {
    match v {
        Value::Null => Ok(()),
        // Skipped: inputs are expected to be NFC already.
        v if v["type"] == "NFC" => Ok(()),
        // An empty normalizer sequence is no normalization at all (DeepSeek).
        v if v["type"] == "Sequence" && v["normalizers"].as_array().is_some_and(|n| n.is_empty()) => Ok(()),
        v => Err(unsupported(format_args!("normalizer {v}"))),
    }
}

/// Whether a `ByteLevel` pre-tokenizer splits with the GPT-2 regex itself.
fn byte_level_uses_regex(v: &Value) -> Result<bool> {
    if v["type"] != "ByteLevel" {
        return Err(unsupported(format_args!("pre_tokenizer {v}: expected ByteLevel")));
    }
    if v["add_prefix_space"].as_bool() == Some(true) {
        return Err(unsupported("ByteLevel add_prefix_space"));
    }
    Ok(v["use_regex"].as_bool().unwrap_or(true))
}

/// An isolating `Split` with one of the known regexes.
fn parse_split(v: &Value) -> Result<Pattern> {
    if v["type"] != "Split" || v["behavior"] != "Isolated" || v["invert"].as_bool() == Some(true) {
        return Err(unsupported(format_args!("pre_tokenizer {v}: expected an isolating Split")));
    }
    v["pattern"]["Regex"].as_str().and_then(Pattern::from_regex).ok_or_else(|| unsupported(format_args!("Split pattern {}", v["pattern"])))
}

/// The DeepSeek chain: isolating splits of newlines/letters/punctuation/
/// trailing whitespace/wide scripts, then individual digits and byte-level.
fn is_deepseek_chain(parts: &[Value]) -> bool {
    let split_is = |i: usize, regex_prefix: &str| {
        parts.get(i).is_some_and(|p| {
            p["type"] == "Split"
                && p["behavior"] == "Isolated"
                && p["pattern"]["Regex"].as_str().is_some_and(|r| r.starts_with(regex_prefix))
        })
    };
    parts.len() == 7
        && split_is(0, "[\r\n]")
        && split_is(1, "\\s?[A-Za-z")
        && split_is(2, "\\s?[!-/")
        && split_is(3, "\\s+$")
        && split_is(4, "[一-")
        && parts[5]["type"] == "Digits"
        && parts[5]["individual_digits"].as_bool() == Some(true)
        && parts[6]["type"] == "ByteLevel"
}

/// `ByteLevel` with its own regex, `Sequence[Split, ByteLevel]` or the chain
/// of DeepSeek or a Falcon.
fn parse_pre_tokenizer(v: &Value) -> Result<Pattern> {
    match v["type"].as_str() {
        Some("ByteLevel") if byte_level_uses_regex(v)? => Ok(Pattern::Gpt2),
        Some("Sequence") => match v["pretokenizers"].as_array().map(Vec::as_slice) {
            Some(parts) if is_deepseek_chain(parts) => Ok(Pattern::DeepSeek),
            Some([split, byte_level]) if !byte_level_uses_regex(byte_level)? => parse_split(split),
            parts => parts
                .and_then(falcon::from_chain)
                .ok_or_else(|| unsupported(format_args!("pre_tokenizer {v}: expected [Split, ByteLevel]"))),
        },
        _ => Err(unsupported(format_args!("pre_tokenizer {v}"))),
    }
}

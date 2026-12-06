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
mod split;
mod unicode;

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fmt::Display;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;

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
}

/// A part of the input: plain text or an added token.
enum Segment<'a> {
    Text(&'a str),
    Added(u32),
}

/// Leftmost-longest matcher over added-token contents.
#[derive(Clone)]
struct AddedMatcher {
    /// Tokens by decreasing length, so the first hit at a position is the longest.
    tokens: Vec<(String, u32)>,
    /// Bytes some token starts with.
    starts: [bool; 256],
}

impl AddedMatcher {
    fn new<'a>(tokens: impl Iterator<Item = &'a AddedToken>) -> Self {
        let mut tokens: Vec<(String, u32)> = tokens.filter(|t| !t.content.is_empty()).map(|t| (t.content.clone(), t.id)).collect();
        tokens.sort_by_key(|(t, _)| Reverse(t.len()));
        let mut starts = [false; 256];
        for (t, _) in &tokens {
            starts[t.as_bytes()[0] as usize] = true;
        }
        Self { tokens, starts }
    }

    /// First match in `text` as `(start, end, id)`.
    fn find(&self, text: &str) -> Option<(usize, usize, u32)> {
        let bytes = text.as_bytes();
        (0..bytes.len())
            .filter(|&i| self.starts[bytes[i] as usize])
            .find_map(|i| self.tokens.iter().find(|(t, _)| bytes[i..].starts_with(t.as_bytes())).map(|(t, id)| (i, i + t.len(), *id)))
    }

    /// Append the segments of `text` to `out`.
    fn split<'a>(&self, mut text: &'a str, out: &mut Vec<Segment<'a>>) {
        while let Some((start, end, id)) = self.find(text) {
            if start > 0 {
                out.push(Segment::Text(&text[..start]));
            }
            out.push(Segment::Added(id));
            text = &text[end..];
        }
        if !text.is_empty() {
            out.push(Segment::Text(text));
        }
    }
}

/// Lookup tables derived from a [`Spec`].
#[derive(Clone)]
struct Core {
    spec: Spec,
    /// Byte-level token string → id.
    ids: HashMap<String, u32>,
    /// Pair → (rank, merged id).
    merges: HashMap<Pair, Pair>,
    /// Id of each single-byte token.
    byte_ids: [Option<u32>; 256],
    /// Decoded bytes of every id.
    bytes: Vec<Vec<u8>>,
    /// Added tokens matched on the raw text, then on the remaining pieces.
    raw_added: AddedMatcher,
    normalized_added: AddedMatcher,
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

impl Core {
    fn new(spec: Spec) -> Result<Self> {
        let ids: HashMap<String, u32> = spec.vocab.iter().enumerate().filter_map(|(i, t)| Some((t.clone()?, i as u32))).collect();
        let token = |id: u32| {
            spec.vocab
                .get(id as usize)
                .and_then(Option::as_deref)
                .ok_or_else(|| format_err(format_args!("merge uses unknown token id {id}")))
        };
        let mut merges = HashMap::with_capacity(spec.merges.len());
        for (rank, &(a, b)) in spec.merges.iter().enumerate() {
            let merged = format!("{}{}", token(a)?, token(b)?);
            let id = *ids.get(&merged).ok_or_else(|| format_err(format_args!("merge result '{merged}' is not in the vocabulary")))?;
            merges.insert((a, b), (rank as u32, id));
        }
        let byte_ids = std::array::from_fn(|b| ids.get(&byte_level::byte_char(b as u8).to_string()).copied());
        let mut size = spec.vocab.len();
        for t in &spec.added_tokens {
            size = size.max(check_id(t.id)? as usize + 1);
        }
        let mut bytes: Vec<Vec<u8>> = spec.vocab.iter().map(|t| t.as_deref().map(byte_level::decode).unwrap_or_default()).collect();
        bytes.resize(size, Vec::new());
        for t in &spec.added_tokens {
            bytes[t.id as usize] = t.content.as_bytes().to_vec();
        }
        let raw_added = AddedMatcher::new(spec.added_tokens.iter().filter(|t| !t.normalized));
        let normalized_added = AddedMatcher::new(spec.added_tokens.iter().filter(|t| t.normalized));
        Ok(Self { spec, ids, merges, byte_ids, bytes, raw_added, normalized_added })
    }

    fn segments<'a>(&self, text: &'a str) -> Vec<Segment<'a>> {
        let mut raw = Vec::new();
        self.raw_added.split(text, &mut raw);
        let mut out = Vec::with_capacity(raw.len());
        for s in raw {
            match s {
                Segment::Text(t) => self.normalized_added.split(t, &mut out),
                added => out.push(added),
            }
        }
        out
    }

    /// Ids of one pre-tokenised piece.
    fn encode_piece(&self, piece: &str) -> Vec<u32> {
        if self.spec.ignore_merges {
            if let Some(&id) = self.ids.get(&byte_level::encode(piece.as_bytes())) {
                return vec![id];
            }
        }
        self.merge(piece.bytes().filter_map(|b| self.byte_ids[b as usize]).collect())
    }

    /// Apply merges one pair at a time, lowest rank first and leftmost among
    /// equal ranks (the order of `tokenizers`' `Word::merge_all`).
    fn merge(&self, mut sym: Vec<u32>) -> Vec<u32> {
        const END: usize = usize::MAX;
        let n = sym.len();
        if n < 2 {
            return sym;
        }
        let mut next: Vec<usize> = (1..n).chain([END]).collect();
        let mut prev: Vec<usize> = [END].into_iter().chain(0..n - 1).collect();
        let mut alive = vec![true; n];
        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<_>, sym: &[u32], left: usize, right: usize| {
            if let Some(&(rank, id)) = self.merges.get(&(sym[left], sym[right])) {
                heap.push(Reverse((rank, left, id)));
            }
        };
        for i in 0..n - 1 {
            push(&mut heap, &sym, i, i + 1);
        }
        while let Some(Reverse((_, left, id))) = heap.pop() {
            let right = next[left];
            // Skip entries whose pair has changed since they were queued.
            if !alive[left] || right == END || self.merges.get(&(sym[left], sym[right])).map(|m| m.1) != Some(id) {
                continue;
            }
            sym[left] = id;
            alive[right] = false;
            next[left] = next[right];
            if next[left] != END {
                prev[next[left]] = left;
                push(&mut heap, &sym, left, next[left]);
            }
            if prev[left] != END {
                push(&mut heap, &sym, prev[left], left);
            }
        }
        std::iter::successors(Some(0), |&i| Some(next[i]).filter(|&j| j != END)).map(|i| sym[i]).collect()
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
    /// id order, merges as `"left right"` strings in rank order, the special
    /// tokens and the pre-tokeniser pattern.
    pub(crate) fn from_parts(
        vocab: Vec<String>,
        merges: &[String],
        added_tokens: Vec<(String, u32)>,
        pre_tokenizer: Pattern,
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
        Self::from_spec(Spec { vocab, merges, added_tokens, pre_tokenizer, ignore_merges: false, eos })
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

// ---- tokenizer.json parsing ----

/// Just enough of a `tokenizer.json` to recognise it and its model type.
#[derive(Deserialize)]
struct Probe {
    model: Option<ModelKind>,
}

#[derive(Deserialize)]
struct ModelKind {
    #[serde(rename = "type")]
    kind: Option<String>,
}

#[derive(Deserialize)]
struct TokenizerFile {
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
    fn into_spec(self) -> Result<Spec> {
        check_normalizer(&self.normalizer)?;
        let pre_tokenizer = parse_pre_tokenizer(&self.pre_tokenizer)?;
        let added_tokens = self.added_tokens.into_iter().map(AddedTokenEntry::into_token).collect::<Result<_>>()?;
        let ignore_merges = self.model.ignore_merges;
        let (vocab, merges) = self.model.into_tables()?;
        Ok(Spec { vocab, merges, added_tokens, pre_tokenizer, ignore_merges, eos: None })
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

/// `ByteLevel` with its own regex, `Sequence[Split, ByteLevel]` or the DeepSeek chain.
fn parse_pre_tokenizer(v: &Value) -> Result<Pattern> {
    match v["type"].as_str() {
        Some("ByteLevel") if byte_level_uses_regex(v)? => Ok(Pattern::Gpt2),
        Some("Sequence") => match v["pretokenizers"].as_array().map(Vec::as_slice) {
            Some(parts) if is_deepseek_chain(parts) => Ok(Pattern::DeepSeek),
            Some([split, byte_level]) if !byte_level_uses_regex(byte_level)? => parse_split(split),
            _ => Err(unsupported(format_args!("pre_tokenizer {v}: expected [Split, ByteLevel]"))),
        },
        _ => Err(unsupported(format_args!("pre_tokenizer {v}"))),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::testing::TempDir;
    use crate::tokenizer::AnyTokenizer;

    const QWEN_REGEX: &str =
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    /// Merges of the fixture, in rank order (byte-level spelling).
    const MERGES: [&str; 9] = ["Ġ Ġ", "h e", "t he", "Ġ the", "i n", "Ġ in", "b c", "a b", "ĠĠ ĠĠ"];
    const ADDED: [(&str, bool); 4] = [("<|endoftext|>", true), ("<|im_start|>", true), ("<|im_end|>", true), ("<|im_end|>x", false)];

    fn qwen_pre_tokenizer() -> Value {
        json!({"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": QWEN_REGEX}, "behavior": "Isolated", "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
        ]})
    }

    /// A small Qwen-style tokenizer.json: the 256 bytes, the merges above,
    /// one unreachable vocabulary word ("abc") and four added tokens.
    fn fixture(pre_tokenizer: Value, pair_merges: bool, ignore_merges: bool) -> String {
        let mut vocab: Vec<String> = (0..=255u8).map(|b| byte_level::encode(&[b])).collect();
        vocab.extend(MERGES.iter().map(|m| m.replace(' ', "")));
        vocab.push("abc".into());
        let merges: Vec<Value> =
            MERGES.iter().map(|m| if pair_merges { json!(m.split(' ').collect::<Vec<_>>()) } else { json!(m) }).collect();
        let n = vocab.len();
        let added: Vec<Value> = ADDED
            .iter()
            .enumerate()
            .map(|(i, (c, special))| json!({"id": n + i, "content": c, "special": special, "normalized": false, "lstrip": false, "rstrip": false, "single_word": false}))
            .collect();
        let vocab: serde_json::Map<String, Value> = vocab.into_iter().enumerate().map(|(i, t)| (t, json!(i))).collect();
        json!({
            "version": "1.0", "added_tokens": added, "normalizer": {"type": "NFC"}, "pre_tokenizer": pre_tokenizer,
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "", "end_of_word_suffix": "",
                      "fuse_unk": false, "byte_fallback": false, "ignore_merges": ignore_merges, "vocab": vocab, "merges": merges}
        })
        .to_string()
    }

    fn qwen() -> HfBpeTokenizer {
        HfBpeTokenizer::from_tokenizer_json(&fixture(qwen_pre_tokenizer(), true, false)).unwrap()
    }

    /// Id of a byte-level spelled token.
    fn id(t: &HfBpeTokenizer, s: &str) -> u32 {
        t.core.ids[s]
    }

    #[test]
    fn merges_follow_rank_order() {
        let t = qwen();
        assert_eq!(t.encode("the in"), [id(&t, "the"), id(&t, "Ġin")]);
        assert_eq!(t.encode(" the"), [id(&t, "Ġthe")]);
        // "b c" outranks "a b", so "abc" never becomes "ab" + "c".
        assert_eq!(t.encode("abc"), [id(&t, "a"), id(&t, "bc")]);
        let lines = HfBpeTokenizer::from_tokenizer_json(&fixture(qwen_pre_tokenizer(), false, false)).unwrap();
        assert_eq!(lines.encode("the in abc"), t.encode("the in abc"));
        let ignore = HfBpeTokenizer::from_tokenizer_json(&fixture(qwen_pre_tokenizer(), true, true)).unwrap();
        assert_eq!(ignore.encode("abc"), [id(&t, "abc")]);
    }

    #[test]
    fn added_tokens_are_matched_first() {
        let t = qwen();
        let (start, end, endx) =
            (t.token_id("<|im_start|>").unwrap(), t.token_id("<|im_end|>").unwrap(), t.token_id("<|im_end|>x").unwrap());
        assert_eq!(t.encode("<|im_start|>the<|im_end|>"), [start, id(&t, "the"), end]);
        // Longest match wins; a space before an added token stays plain text.
        assert_eq!(t.encode("<|im_end|>x <|im_start|>"), [endx, id(&t, "Ġ"), start]);
        assert_eq!(t.decode(&t.encode("a<|im_end|>x<|im_end|>")), "a<|im_end|>x<|im_end|>");
        assert_eq!(t.eos_id(), t.token_id(EOS_TOKEN));
        assert_eq!(t.clone().with_eos(Some(end)).eos_id(), Some(end));
        assert_eq!(t.vocab_size(), 256 + MERGES.len() + 1 + ADDED.len());
    }

    #[test]
    fn pre_tokenizer_boundaries() {
        let t = qwen();
        let sp = id(&t, "Ġ");
        // `\s+(?!\S)` leaves the last space for the next word: no "ĠĠ" merge.
        assert_eq!(t.encode("a  the"), [id(&t, "a"), sp, id(&t, "Ġthe")]);
        assert_eq!(t.encode("a    "), [id(&t, "a"), id(&t, "ĠĠĠĠ")]);
        assert_eq!(t.encode("IT'S"), [id(&t, "I"), id(&t, "T"), id(&t, "'"), id(&t, "S")]);
        assert_eq!(t.encode("12"), [id(&t, "1"), id(&t, "2")]);
        for s in ["Hello,  world!\n\n\tfn main() {\r\n}  ", "Привет, 世界! 🙂 12345.678 we're", "", " ", "\n"] {
            assert_eq!(t.decode(&t.encode(s)), s);
        }
    }

    #[test]
    fn gpt2_byte_level_regex() {
        let gpt2 = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true});
        let t = HfBpeTokenizer::from_tokenizer_json(&fixture(gpt2, true, false)).unwrap();
        assert_eq!(t.encode("12 in"), [id(&t, "1"), id(&t, "2"), id(&t, "Ġin")]);
        assert_eq!(t.encode("'S"), [id(&t, "'"), id(&t, "S")]);
    }

    #[test]
    fn unsupported_configurations_are_rejected() {
        let whitespace = json!({"type": "Whitespace"});
        let other_regex = json!({"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": r"\w+"}, "behavior": "Isolated", "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}
        ]});
        for pre in [whitespace, other_regex] {
            let err = HfBpeTokenizer::from_tokenizer_json(&fixture(pre, true, false)).err().unwrap();
            assert!(err.to_string().contains("unsupported"), "{err}");
        }
        let unigram = json!({"model": {"type": "Unigram", "vocab": [["a", 0.0]]}}).to_string();
        assert!(HfBpeTokenizer::from_tokenizer_json(&unigram).is_err());
    }

    #[test]
    fn serde_roundtrip_and_load() {
        let t = qwen().with_eos(Some(3));
        let json = AnyTokenizer::from(t.clone()).to_json().unwrap();
        let back = AnyTokenizer::from_json(&json).unwrap();
        assert_eq!(back.kind(), "hf");
        assert_eq!(back.to_json().unwrap(), json);
        let text = "<|im_start|>the in abc  12<|im_end|>";
        assert_eq!(back.encode(text), t.encode(text));
        assert_eq!(back.eos_id(), Some(3));
        // `.trit` headers embed the tokenizer as a JSON value.
        let value: AnyTokenizer = serde_json::from_value(serde_json::to_value(&back).unwrap()).unwrap();
        assert_eq!(value.to_json().unwrap(), json);

        let dir = TempDir::new("hf-tokenizer");
        let path = dir.file("tokenizer.json");
        std::fs::write(&path, fixture(qwen_pre_tokenizer(), true, false)).unwrap();
        let loaded = AnyTokenizer::load(&path).unwrap();
        assert_eq!(loaded.kind(), "hf");
        assert_eq!(loaded.encode(text), t.encode(text));
    }

    /// Compare against ids produced by HuggingFace `tokenizers`:
    /// `TRIT_HF_TOKENIZER=tokenizer.json TRIT_HF_CORPUS=cases.jsonl cargo test --release -- --ignored hf_parity`,
    /// where every line of the corpus is `{"text": ..., "ids": [...]}`.
    #[test]
    #[ignore]
    fn hf_parity() {
        let (Ok(tok), Ok(corpus)) = (std::env::var("TRIT_HF_TOKENIZER"), std::env::var("TRIT_HF_CORPUS")) else {
            panic!("set TRIT_HF_TOKENIZER and TRIT_HF_CORPUS");
        };
        let t = HfBpeTokenizer::from_tokenizer_json(&std::fs::read_to_string(tok).unwrap()).unwrap();
        let t2: HfBpeTokenizer = serde_json::from_str(&serde_json::to_string(&t).unwrap()).unwrap();
        eprintln!("vocabulary {}, serialised {} bytes", t.vocab_size(), serde_json::to_string(&t).unwrap().len());
        let mut failures = 0;
        let lines = std::fs::read_to_string(corpus).unwrap();
        for (n, line) in lines.lines().enumerate() {
            let case: Value = serde_json::from_str(line).unwrap();
            let text = case["text"].as_str().unwrap();
            let want: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            let got = t.encode(text);
            if got != want || t2.encode(text) != want || t.decode(&got) != text {
                failures += 1;
                eprintln!("case {n} {text:?}\n  want {want:?}\n  got  {got:?}");
            }
        }
        eprintln!("{} cases, {failures} mismatches", lines.lines().count());
        assert_eq!(failures, 0);
    }
}

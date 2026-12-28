//! Byte-level byte-pair encoding.
//!
//! The base vocabulary is the 256 byte values, so any input can be encoded
//! without unknown tokens. Training greedily merges the most frequent adjacent
//! pair (ties broken by the smaller pair) with incremental pair statistics.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use serde::{Deserialize, Serialize};

use super::words::{encode_words, WordCache};
use super::{Tokenizer, EOS_TOKEN};

type Pair = (u32, u32);

const BYTE_VOCAB: usize = 256;

#[derive(Serialize, Deserialize)]
struct BpeData {
    merges: Vec<Pair>,
    specials: Vec<String>,
}

/// Byte-level BPE tokenizer.
pub struct BpeTokenizer {
    merges: Vec<Pair>,
    ranks: HashMap<Pair, u32>,
    tokens: Vec<Vec<u8>>,
    specials: Vec<String>,
    cache: WordCache,
}

impl Clone for BpeTokenizer {
    fn clone(&self) -> Self {
        Self::from_merges(self.merges.clone(), self.specials.clone())
    }
}

impl Serialize for BpeTokenizer {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        BpeData { merges: self.merges.clone(), specials: self.specials.clone() }.serialize(s)
    }
}

impl<'de> Deserialize<'de> for BpeTokenizer {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let data = BpeData::deserialize(d)?;
        Self::checked(data.merges, data.specials).map_err(serde::de::Error::custom)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CharClass {
    Letter,
    Digit,
    Space,
    Other,
}

fn class_of(c: char) -> CharClass {
    if c.is_alphabetic() {
        CharClass::Letter
    } else if c.is_numeric() {
        CharClass::Digit
    } else if c.is_whitespace() {
        CharClass::Space
    } else {
        CharClass::Other
    }
}

/// Split text into words: runs of one character class, where a single space
/// attaches to the following word (`" hello"`), as in GPT-2.
pub(crate) fn pretokenize(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut prev: Option<CharClass> = None;
    for (i, c) in text.char_indices() {
        let cls = class_of(c);
        if let Some(p) = prev {
            let joins_space = p == CharClass::Space && cls != CharClass::Space && &text[start..i] == " ";
            if p != cls && !joins_space {
                out.push(&text[start..i]);
                start = i;
            }
        }
        prev = Some(cls);
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

/// Adjacent symbol pairs of a word.
fn pairs(symbols: &[u32]) -> impl Iterator<Item = Pair> + '_ {
    symbols.windows(2).map(|p| (p[0], p[1]))
}

/// A word as its initial byte symbols.
fn byte_symbols(word: &str) -> Vec<u32> {
    word.bytes().map(u32::from).collect()
}

/// Token id created by merge number `rank`.
fn merge_id(rank: usize) -> u32 {
    (BYTE_VOCAB + rank) as u32
}

/// Replace every occurrence of `pair` in `symbols` with `id`.
fn merge_pair(symbols: &mut Vec<u32>, pair: Pair, id: u32) -> bool {
    let mut changed = false;
    let mut i = 0;
    let mut out = Vec::with_capacity(symbols.len());
    while i < symbols.len() {
        if i + 1 < symbols.len() && (symbols[i], symbols[i + 1]) == pair {
            out.push(id);
            i += 2;
            changed = true;
        } else {
            out.push(symbols[i]);
            i += 1;
        }
    }
    *symbols = out;
    changed
}

impl BpeTokenizer {
    /// Rebuild a tokenizer from its merge list.
    ///
    /// # Panics
    ///
    /// If a merge uses a token that does not exist before it (deserialising
    /// reports that as an error instead).
    pub fn from_merges(merges: Vec<Pair>, specials: Vec<String>) -> Self {
        Self::checked(merges, specials).unwrap_or_else(|e| panic!("{e}"))
    }

    /// [`Self::from_merges`] for untrusted merge lists: merge `r` may only
    /// join the 256 bytes and the tokens of earlier merges, and no special
    /// token may be empty (it would match everywhere, and encoding never end).
    fn checked(merges: Vec<Pair>, specials: Vec<String>) -> Result<Self, String> {
        if let Some(i) = specials.iter().position(String::is_empty) {
            return Err(format!("BPE special token {i} is empty"));
        }
        let mut tokens: Vec<Vec<u8>> = (0..BYTE_VOCAB).map(|b| vec![b as u8]).collect();
        let mut ranks = HashMap::with_capacity(merges.len());
        for (r, &(a, b)) in merges.iter().enumerate() {
            let token = |id: u32| tokens.get(id as usize).ok_or_else(|| format!("BPE merge {r} uses unknown token id {id}"));
            let t = [token(a)?.as_slice(), token(b)?.as_slice()].concat();
            tokens.push(t);
            ranks.insert((a, b), r as u32);
        }
        Ok(Self { merges, ranks, tokens, specials, cache: WordCache::default() })
    }

    /// Learn merges from `texts` until the vocabulary has `vocab_size` entries
    /// (including the end-of-text special) or no pair occurs `min_frequency` times.
    pub fn train<'a>(texts: impl IntoIterator<Item = &'a str>, vocab_size: usize, min_frequency: u64) -> Self {
        let specials = vec![EOS_TOKEN.to_string()];
        let target_merges = vocab_size.saturating_sub(BYTE_VOCAB + specials.len());

        let mut counts: HashMap<&str, u64> = HashMap::new();
        for text in texts {
            for w in pretokenize(text) {
                *counts.entry(w).or_default() += 1;
            }
        }
        let mut words: Vec<(Vec<u32>, u64)> = counts.into_iter().map(|(w, c)| (byte_symbols(w), c)).collect();
        words.sort_unstable();

        let mut pair_counts: HashMap<Pair, u64> = HashMap::new();
        let mut where_: HashMap<Pair, HashSet<usize>> = HashMap::new();
        for (wi, (sym, c)) in words.iter().enumerate() {
            for pair in pairs(sym) {
                *pair_counts.entry(pair).or_default() += c;
                where_.entry(pair).or_default().insert(wi);
            }
        }
        let mut heap: BinaryHeap<(u64, Reverse<Pair>)> = pair_counts.iter().map(|(&p, &c)| (c, Reverse(p))).collect();

        // Not reserved: `vocab_size` is only an upper bound.
        let mut merges = Vec::new();
        while merges.len() < target_merges {
            let Some((count, Reverse(pair))) = heap.pop() else { break };
            if pair_counts.get(&pair).copied() != Some(count) {
                continue; // stale entry
            }
            if count < min_frequency {
                break;
            }
            let id = merge_id(merges.len());
            merges.push(pair);
            let mut touched: HashSet<Pair> = HashSet::new();
            for wi in where_.remove(&pair).unwrap_or_default() {
                let (sym, c) = &mut words[wi];
                let before: Vec<Pair> = pairs(sym).collect();
                if !merge_pair(sym, pair, id) {
                    continue;
                }
                for p in before {
                    let e = pair_counts.entry(p).or_default();
                    *e = e.saturating_sub(*c);
                    touched.insert(p);
                }
                for p in pairs(sym) {
                    *pair_counts.entry(p).or_default() += *c;
                    where_.entry(p).or_default().insert(wi);
                    touched.insert(p);
                }
            }
            pair_counts.remove(&pair);
            for p in touched {
                if let Some(&c) = pair_counts.get(&p) {
                    if c > 0 {
                        heap.push((c, Reverse(p)));
                    }
                }
            }
        }
        Self::from_merges(merges, specials)
    }

    pub fn num_merges(&self) -> usize {
        self.merges.len()
    }

    /// Byte string of a token id.
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.tokens.get(id as usize).map(Vec::as_slice)
    }

    fn special_id(&self, i: usize) -> u32 {
        (self.tokens.len() + i) as u32
    }

    fn merge_word(&self, word: &str) -> Vec<u32> {
        let mut sym = byte_symbols(word);
        loop {
            let best = pairs(&sym).filter_map(|p| self.ranks.get(&p).map(|&r| (r, p))).min();
            let Some((rank, pair)) = best else { break };
            merge_pair(&mut sym, pair, merge_id(rank as usize));
        }
        sym
    }

    fn encode_plain(&self, text: &str) -> Vec<u32> {
        encode_words(&pretokenize(text), |w| self.cache.get_or_encode(w, |w| self.merge_word(w)))
    }
}

impl Tokenizer for BpeTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        loop {
            let next = self.specials.iter().enumerate().filter_map(|(i, s)| rest.find(s.as_str()).map(|p| (p, i))).min();
            match next {
                Some((pos, i)) => {
                    out.extend(self.encode_plain(&rest[..pos]));
                    out.push(self.special_id(i));
                    rest = &rest[pos + self.specials[i].len()..];
                }
                None => {
                    out.extend(self.encode_plain(rest));
                    return out;
                }
            }
        }
    }

    fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in ids {
            match self.tokens.get(id as usize) {
                Some(t) => out.extend_from_slice(t),
                None => {
                    if let Some(s) = self.specials.get(id as usize - self.tokens.len()) {
                        out.extend_from_slice(s.as_bytes());
                    }
                }
            }
        }
        out
    }

    fn vocab_size(&self) -> usize {
        self.tokens.len() + self.specials.len()
    }

    fn eos_id(&self) -> Option<u32> {
        self.token_id(EOS_TOKEN)
    }

    fn token_id(&self, token: &str) -> Option<u32> {
        self.specials.iter().position(|s| s == token).map(|i| self.special_id(i))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pretokenizer_splits_words() {
        assert_eq!(pretokenize("Hello world, 42  times!\n"), vec!["Hello", " world", ",", " 42", "  ", "times", "!", "\n"]);
    }

    #[test]
    fn train_encode_decode() {
        let text = "the cat sat on the mat. the cat ate the rat. привет мир, привет!";
        let t = BpeTokenizer::train([text], 300, 2);
        assert!(t.num_merges() > 0 && t.vocab_size() <= 300);
        let ids = t.encode(text);
        assert!(ids.len() < text.len());
        assert_eq!(t.decode(&ids), text);
        let unseen = "zebra ⚡ quux";
        assert_eq!(t.decode(&t.encode(unseen)), unseen);
    }

    #[test]
    fn special_tokens_and_serde() {
        let t = BpeTokenizer::train(["aaaa bbbb aaaa"], 270, 1);
        let ids = t.encode(&format!("aa{EOS_TOKEN}bb"));
        assert!(ids.contains(&t.eos_id().unwrap()));
        assert_eq!(t.token_id(EOS_TOKEN), t.eos_id());
        assert_eq!(t.encode(EOS_TOKEN), vec![t.eos_id().unwrap()]);
        assert_eq!(t.token_id("aa"), None);
        let json = serde_json::to_string(&t).unwrap();
        let back: BpeTokenizer = serde_json::from_str(&json).unwrap();
        assert_eq!(back.encode("aaaa bbbb"), t.encode("aaaa bbbb"));
        assert_eq!(back.decode(&ids), format!("aa{EOS_TOKEN}bb"));
    }

    /// A merge may only join bytes and earlier merges: an id past them (from
    /// a hand-edited or corrupt tokenizer file) is a JSON error, not a panic.
    #[test]
    fn merges_with_unknown_tokens_are_rejected() {
        let parse = |merges: &str| serde_json::from_str::<BpeTokenizer>(&format!(r#"{{"merges":{merges},"specials":[]}}"#));
        let ok = parse("[[97,98],[256,99]]").expect("merge 1 joins merge 0 and a byte");
        assert_eq!(ok.token_bytes(257), Some(&b"abc"[..]));
        for (merges, id) in [("[[99999,1]]", 99999), ("[[1,256]]", 256), ("[[97,98],[257,99]]", 257)] {
            let err = parse(merges).err().expect("unknown token accepted").to_string();
            assert!(err.contains(&format!("uses unknown token id {id}")), "{merges}: {err}");
        }
    }

    /// An empty special token matches everywhere, so encoding would never
    /// advance: such a file is refused.
    #[test]
    fn empty_special_tokens_are_rejected() {
        let err = serde_json::from_str::<BpeTokenizer>(r#"{"merges":[],"specials":["<s>",""]}"#).err().expect("accepted");
        assert!(err.to_string().contains("special token 1 is empty"), "{err}");
    }

    /// The vocabulary asked for only bounds the merges learnt.
    #[test]
    fn a_huge_vocabulary_allocates_nothing_up_front() {
        let t = BpeTokenizer::train(["abab abab"], usize::MAX, 1);
        assert!(t.num_merges() < 10);
    }
}

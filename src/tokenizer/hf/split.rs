//! Hand-written matchers for the pre-tokenisation regexes of the supported
//! tokenizer families, with the exact semantics of the regex engine used by
//! HuggingFace `tokenizers` (Oniguruma): alternatives are tried left to right
//! and the first that matches wins, quantifiers are greedy and backtrack.
//!
//! Every character belongs to exactly one class — letter (`\p{L}`), number
//! (`\p{N}`), whitespace (`\s`) or other — so each pattern matches at every
//! position and splitting never leaves unmatched gaps.
//!
//! `\p{L}` is [`is_letter`], `\p{N}` is [`char::is_numeric`] and `\s` is
//! [`char::is_whitespace`] (Oniguruma's `\s` is the same set). They follow the
//! standard library's Unicode version, so characters assigned after the
//! regex engine's Unicode version may be classified differently.

use serde::{Deserialize, Serialize};

use super::falcon;
use super::unicode::{is_letter, is_mark};

/// Pre-tokenisation pattern of a supported tokenizer family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Pattern {
    /// GPT-2 (`ByteLevel` with `use_regex: true`).
    Gpt2,
    /// Qwen2 / Qwen2.5 / Qwen3: single digits.
    Qwen2,
    /// Llama 3: like Qwen2 but with runs of up to three digits.
    Llama3,
    /// Qwen3.5: like Qwen2 with combining marks (`\p{M}`) counted as letters.
    Qwen35,
    /// DeepSeek: a sequence of isolated splits (newlines, latin letters,
    /// punctuation, trailing whitespace, wide scripts) plus individual digits.
    DeepSeek,
    /// Falcon3: punctuation split off, GPT-2, individual digits (also those
    /// that the byte-level alphabet has for parts of characters).
    Falcon3,
    /// Falcon-E: punctuation split off, then words that end before a capital.
    FalconE,
}

const GPT2_REGEX: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
const QWEN2_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN35_REGEX: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const LLAMA3_REGEX: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const DEEPSEEK_LETTERS: &[(char, char)] = &[
    ('\u{41}', '\u{5a}'),
    ('\u{61}', '\u{7a}'),
    ('\u{b5}', '\u{b5}'),
    ('\u{c0}', '\u{d6}'),
    ('\u{d8}', '\u{f6}'),
    ('\u{f8}', '\u{1ba}'),
    ('\u{1bc}', '\u{1bf}'),
    ('\u{1c4}', '\u{293}'),
    ('\u{295}', '\u{2af}'),
    ('\u{370}', '\u{373}'),
    ('\u{376}', '\u{376}'),
    ('\u{377}', '\u{377}'),
    ('\u{37b}', '\u{37d}'),
    ('\u{37f}', '\u{37f}'),
    ('\u{386}', '\u{386}'),
    ('\u{388}', '\u{38a}'),
    ('\u{38c}', '\u{38c}'),
    ('\u{38e}', '\u{3a1}'),
    ('\u{3a3}', '\u{3f5}'),
    ('\u{3f7}', '\u{481}'),
    ('\u{48a}', '\u{52f}'),
    ('\u{531}', '\u{556}'),
    ('\u{10a0}', '\u{10c5}'),
    ('\u{13a0}', '\u{13f5}'),
    ('\u{13f8}', '\u{13fd}'),
    ('\u{1c90}', '\u{1cba}'),
    ('\u{1cbd}', '\u{1cbf}'),
    ('\u{1d00}', '\u{1d2b}'),
    ('\u{1d6b}', '\u{1d77}'),
    ('\u{1d79}', '\u{1d9a}'),
    ('\u{1e00}', '\u{1f15}'),
    ('\u{1f18}', '\u{1f1d}'),
    ('\u{1f20}', '\u{1f45}'),
    ('\u{1f48}', '\u{1f4d}'),
    ('\u{1f50}', '\u{1f57}'),
    ('\u{1f59}', '\u{1f59}'),
    ('\u{1f5b}', '\u{1f5b}'),
    ('\u{1f5d}', '\u{1f5d}'),
    ('\u{1f5f}', '\u{1f7d}'),
    ('\u{1f80}', '\u{1fb4}'),
    ('\u{1fb6}', '\u{1fbc}'),
    ('\u{1fbe}', '\u{1fbe}'),
    ('\u{1fc2}', '\u{1fc4}'),
    ('\u{1fc6}', '\u{1fcc}'),
    ('\u{1fd0}', '\u{1fd3}'),
    ('\u{1fd6}', '\u{1fdb}'),
    ('\u{1fe0}', '\u{1fec}'),
    ('\u{1ff2}', '\u{1ff4}'),
    ('\u{1ff6}', '\u{1ffc}'),
    ('\u{2102}', '\u{2102}'),
    ('\u{2107}', '\u{2107}'),
    ('\u{210a}', '\u{2113}'),
    ('\u{2115}', '\u{2115}'),
    ('\u{2119}', '\u{211d}'),
    ('\u{2124}', '\u{2124}'),
    ('\u{2126}', '\u{2126}'),
    ('\u{2128}', '\u{2128}'),
    ('\u{212a}', '\u{212d}'),
    ('\u{212f}', '\u{2134}'),
    ('\u{2139}', '\u{2139}'),
    ('\u{213c}', '\u{213f}'),
    ('\u{2145}', '\u{2149}'),
    ('\u{214e}', '\u{214e}'),
    ('\u{2183}', '\u{2183}'),
    ('\u{2184}', '\u{2184}'),
    ('\u{2c00}', '\u{2c7b}'),
    ('\u{2c7e}', '\u{2ce4}'),
    ('\u{2ceb}', '\u{2cee}'),
    ('\u{2cf2}', '\u{2cf2}'),
    ('\u{2cf3}', '\u{2cf3}'),
    ('\u{a640}', '\u{a66d}'),
    ('\u{a680}', '\u{a69b}'),
    ('\u{a722}', '\u{a76f}'),
    ('\u{a771}', '\u{a787}'),
    ('\u{a78b}', '\u{a78e}'),
    ('\u{ab70}', '\u{abbf}'),
    ('\u{fb00}', '\u{fb06}'),
    ('\u{fb13}', '\u{fb17}'),
    ('\u{ff21}', '\u{ff3a}'),
    ('\u{ff41}', '\u{ff5a}'),
    ('\u{10400}', '\u{1044f}'),
    ('\u{104b0}', '\u{104d3}'),
    ('\u{104d8}', '\u{104fb}'),
    ('\u{10c80}', '\u{10cb2}'),
    ('\u{10cc0}', '\u{10cf2}'),
    ('\u{118a0}', '\u{118df}'),
    ('\u{1e900}', '\u{1e943}'),
];
const DEEPSEEK_PUNCT: &[(char, char)] = &[
    ('\u{21}', '\u{2f}'),
    ('\u{3a}', '\u{7e}'),
    ('\u{ff01}', '\u{ff0f}'),
    ('\u{ff1a}', '\u{ff5e}'),
    ('\u{2018}', '\u{201f}'),
    ('\u{3000}', '\u{3002}'),
];
const DEEPSEEK_WIDE: &[(char, char)] = &[('\u{4e00}', '\u{9fa5}'), ('\u{800}', '\u{4e00}'), ('\u{ac00}', '\u{d7ff}')];

/// A character class predicate.
type CharClass = fn(char) -> bool;

fn in_ranges(ranges: &[(char, char)], c: char) -> bool {
    ranges.iter().any(|&(a, b)| c >= a && c <= b)
}

fn is_ds_letter(c: char) -> bool {
    in_ranges(DEEPSEEK_LETTERS, c)
}

fn is_ds_punct(c: char) -> bool {
    in_ranges(DEEPSEEK_PUNCT, c)
}

fn is_ds_wide(c: char) -> bool {
    in_ranges(DEEPSEEK_WIDE, c)
}

/// Suffixes of English contractions, in pattern order.
const CONTRACTIONS: [&str; 7] = ["s", "t", "re", "ve", "m", "ll", "d"];

pub(super) fn is_number(c: char) -> bool {
    c.is_numeric()
}

fn is_space(c: char) -> bool {
    c.is_whitespace()
}

pub(super) fn is_newline(c: char) -> bool {
    matches!(c, '\r' | '\n')
}

/// `[^\s\p{L}\p{N}]`
pub(super) fn is_other(c: char) -> bool {
    !is_space(c) && !is_letter(c) && !is_number(c)
}

/// `[\p{L}\p{M}]`
fn is_letter_or_mark(c: char) -> bool {
    is_letter(c) || is_mark(c)
}

/// `[^\s\p{L}\p{M}\p{N}]`
fn is_other_than_mark(c: char) -> bool {
    is_other(c) && !is_mark(c)
}

/// Byte length of the longest prefix of `s` of at most `max` characters
/// that all satisfy `pred`.
pub(super) fn run_max(s: &str, max: usize, pred: fn(char) -> bool) -> usize {
    s.chars().take(max).take_while(|&c| pred(c)).map(char::len_utf8).sum()
}

/// Byte length of the longest prefix of `s` whose characters satisfy `pred`.
pub(super) fn run(s: &str, pred: fn(char) -> bool) -> usize {
    run_max(s, usize::MAX, pred)
}

pub(super) fn nonzero(n: usize) -> Option<usize> {
    (n > 0).then_some(n)
}

/// Case-insensitive character comparison against an ASCII pattern letter,
/// with Unicode simple case folding (`ſ` folds to `s`).
fn eq_fold(c: char, pattern: char) -> bool {
    c.eq_ignore_ascii_case(&pattern) || (pattern == 's' && c == 'ſ')
}

/// `'s|'t|'re|'ve|'m|'ll|'d`, optionally case-insensitive.
fn contraction(s: &str, ignore_case: bool) -> Option<usize> {
    let rest = s.strip_prefix('\'')?;
    CONTRACTIONS.iter().find_map(|suffix| {
        let mut chars = rest.char_indices();
        for p in suffix.chars() {
            let (_, c) = chars.next()?;
            if !(c == p || ignore_case && eq_fold(c, p)) {
                return None;
            }
        }
        Some(1 + chars.next().map_or(rest.len(), |(i, _)| i))
    })
}

/// ` ?X+` for a character class `X`.
pub(super) fn space_prefixed(s: &str, pred: fn(char) -> bool) -> Option<usize> {
    let prefix = usize::from(s.starts_with(' ') && s[1..].starts_with(pred));
    nonzero(run(&s[prefix..], pred)).map(|n| prefix + n)
}

/// `[^\r\n\p{L}\p{N}]?L+` for the letter class `letters`.
fn prefixed_letters(s: &str, letters: fn(char) -> bool) -> Option<usize> {
    let c = s.chars().next()?;
    if !is_newline(c) && !is_letter(c) && !is_number(c) {
        if let Some(n) = nonzero(run(&s[c.len_utf8()..], letters)) {
            return Some(c.len_utf8() + n);
        }
    }
    nonzero(run(s, letters))
}

/// ` ?O+[\r\n]*` for the symbol class `other`.
fn symbols_then_newlines(s: &str, other: fn(char) -> bool) -> Option<usize> {
    space_prefixed(s, other).map(|n| n + run(&s[n..], is_newline))
}

/// `\s*[\r\n]+`: whitespace up to and including its last line break.
pub(super) fn through_newline(s: &str) -> Option<usize> {
    s[..run(s, is_space)].rfind(is_newline).map(|i| i + 1)
}

/// `\s+(?!\S)`: a whitespace run, minus its last character when text follows
/// (that character then belongs to the next piece).
fn space_not_before_text(s: &str) -> Option<usize> {
    let n = nonzero(run(s, is_space))?;
    if n == s.len() {
        return Some(n);
    }
    let last = s[..n].chars().next_back().map_or(0, char::len_utf8);
    nonzero(n - last)
}

impl Pattern {
    /// The pattern a `Split` pre-tokenizer regex stands for, if supported.
    pub fn from_regex(regex: &str) -> Option<Self> {
        [(GPT2_REGEX, Self::Gpt2), (QWEN2_REGEX, Self::Qwen2), (LLAMA3_REGEX, Self::Llama3), (QWEN35_REGEX, Self::Qwen35)]
            .into_iter()
            .find(|(r, _)| *r == regex)
            .map(|(_, p)| p)
    }

    /// The pattern of a GGUF `tokenizer.ggml.pre` name, if supported. Names
    /// follow llama.cpp's `llama-vocab.cpp`; only those whose regex one of the
    /// patterns implements exactly are accepted.
    pub fn from_gguf_pre(pre: &str) -> Option<Self> {
        Some(match pre {
            "gpt2" | "gpt-2" | "phi-2" => Self::Gpt2,
            "qwen2" | "deepseek-r1-qwen" => Self::Qwen2,
            "qwen35" | "qwen4" => Self::Qwen35,
            "llama3" | "llama-v3" | "llama-bpe" | "dbrx" | "smaug-bpe" | "glm4" | "chatglm-bpe" => Self::Llama3,
            // llama.cpp has Llama 3's pattern for `falcon3`; trit follows the
            // chain of the model's tokenizer.json. `falcon_e` is bitnet.cpp's.
            "falcon3" => Self::Falcon3,
            "falcon_e" => Self::FalconE,
            "deepseek-llm" | "deepseek-v3" | "deepseek-v2" => Self::DeepSeek,
            _ => return None,
        })
    }

    /// Byte length of the match at the start of a non-empty `s`.
    fn match_len(self, s: &str) -> usize {
        let m = match self {
            Self::DeepSeek => unreachable!("DeepSeek pieces are precomputed"),
            Self::FalconE => falcon::falcon_e_match(s),
            Self::Gpt2 | Self::Falcon3 => contraction(s, false)
                .or_else(|| space_prefixed(s, is_letter))
                .or_else(|| space_prefixed(s, is_number))
                .or_else(|| space_prefixed(s, is_other)),
            Self::Qwen2 | Self::Llama3 | Self::Qwen35 => {
                let qwen35 = self == Self::Qwen35;
                let letters: CharClass = if qwen35 { is_letter_or_mark } else { is_letter };
                let other: CharClass = if qwen35 { is_other_than_mark } else { is_other };
                contraction(s, true)
                    .or_else(|| prefixed_letters(s, letters))
                    .or_else(|| nonzero(run_max(s, self.max_digits(), is_number)))
                    .or_else(|| symbols_then_newlines(s, other))
                    .or_else(|| through_newline(s))
            }
        };
        // `\s+(?!\S)|\s+`; every character is in some class, so the fallback
        // only guards against an infinite loop.
        m.or_else(|| space_not_before_text(s))
            .or_else(|| nonzero(run(s, is_space)))
            .unwrap_or_else(|| s.chars().next().map_or(0, char::len_utf8))
    }

    fn max_digits(self) -> usize {
        match self {
            Self::Llama3 => 3,
            _ => 1,
        }
    }

    /// Split `text` into pre-tokens (every match is its own piece).
    pub fn split(self, text: &str) -> Pieces<'_> {
        let precomputed = match self {
            Self::DeepSeek => Some(deepseek_pieces(text).into_iter()),
            Self::Falcon3 | Self::FalconE => Some(falcon::pieces(text, |s| self.match_len(s)).into_iter()),
            _ => None,
        };
        Pieces { rest: text, pattern: self, precomputed }
    }
}

/// `match` at the start of `s`, as the length of the match.
type Matcher = fn(&str) -> Option<usize>;

/// Isolate every match of `m` inside each piece: matches become pieces of
/// their own, the spans between them stay for the next pre-tokenizer.
fn isolate(pieces: Vec<&str>, m: Matcher) -> Vec<&str> {
    let mut out = Vec::new();
    for piece in pieces {
        let (mut pos, mut span) = (0, 0);
        while pos < piece.len() {
            if let Some(n) = m(&piece[pos..]) {
                if span < pos {
                    out.push(&piece[span..pos]);
                }
                out.push(&piece[pos..pos + n]);
                pos += n;
                span = pos;
            } else {
                pos += piece[pos..].chars().next().map_or(1, char::len_utf8);
            }
        }
        if span < piece.len() {
            out.push(&piece[span..]);
        }
    }
    out
}

fn one_newline(s: &str) -> Option<usize> {
    let c = s.chars().next()?;
    is_newline(c).then_some(c.len_utf8())
}

/// `[wide]+`: a run of wide-script characters (no leading whitespace).
fn wide_run(s: &str) -> Option<usize> {
    nonzero(run(s, is_ds_wide))
}

fn one_digit(s: &str) -> Option<usize> {
    let c = s.chars().next()?;
    c.is_numeric().then_some(c.len_utf8())
}

/// `\s?[class]+` at the start of `s`: the leading whitespace only counts
/// when at least one class character follows.
fn spaced_run(class: CharClass) -> Matcher {
    fn make(class: CharClass) -> Matcher {
        if std::ptr::fn_addr_eq(class, is_ds_letter as CharClass) {
            |s: &str| {
                let ws = s.chars().next().filter(|c| c.is_whitespace()).map_or(0, char::len_utf8);
                nonzero(run(&s[ws..], is_ds_letter)).map(|n| ws + n)
            }
        } else {
            |s: &str| {
                let ws = s.chars().next().filter(|c| c.is_whitespace()).map_or(0, char::len_utf8);
                nonzero(run(&s[ws..], is_ds_punct)).map(|n| ws + n)
            }
        }
    }
    make(class)
}

/// `\s+$`: a whitespace run reaching the end of the piece.
fn trailing_space(s: &str) -> Option<usize> {
    let n = run(s, is_space);
    (n > 0 && n == s.len()).then_some(n)
}

/// The DeepSeek pre-tokenizer chain: newline isolation, latin letters,
/// punctuation, trailing whitespace, wide scripts, then individual digits
/// inside whatever is left.
fn deepseek_pieces(text: &str) -> Vec<&str> {
    let mut pieces = vec![text];
    for m in [
        one_newline as Matcher,
        spaced_run(is_ds_letter),
        spaced_run(is_ds_punct),
        trailing_space as Matcher,
        wide_run as Matcher,
        one_digit as Matcher,
    ] {
        pieces = isolate(pieces, m);
    }
    pieces
}

/// Iterator over the pieces of [`Pattern::split`].
pub struct Pieces<'a> {
    rest: &'a str,
    pattern: Pattern,
    /// The pieces of a chain of splits.
    precomputed: Option<std::vec::IntoIter<&'a str>>,
}

impl<'a> Iterator for Pieces<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<&'a str> {
        if let Some(pieces) = &mut self.precomputed {
            return pieces.next();
        }
        if self.rest.is_empty() {
            return None;
        }
        let (piece, rest) = self.rest.split_at(self.pattern.match_len(self.rest));
        self.rest = rest;
        Some(piece)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(p: Pattern, s: &str) -> Vec<&str> {
        p.split(s).collect()
    }

    #[test]
    fn regex_detection() {
        assert_eq!(Pattern::from_regex(QWEN2_REGEX), Some(Pattern::Qwen2));
        assert_eq!(Pattern::from_regex(r"\s+"), None);
    }

    #[test]
    fn gguf_pre_names() {
        assert_eq!(Pattern::from_gguf_pre("qwen2"), Some(Pattern::Qwen2));
        assert_eq!(Pattern::from_gguf_pre("llama-bpe"), Some(Pattern::Llama3));
        assert_eq!(Pattern::from_gguf_pre("gpt-2"), Some(Pattern::Gpt2));
        assert_eq!(Pattern::from_gguf_pre("glm4"), Some(Pattern::Llama3));
        assert_eq!(Pattern::from_gguf_pre("falcon3"), Some(Pattern::Falcon3));
        assert_eq!(Pattern::from_gguf_pre("falcon_e"), Some(Pattern::FalconE));
        assert_eq!(Pattern::from_gguf_pre("bloom"), None);
        // Qwen keeps a blank line in one piece; GPT-2 splits it.
        assert_eq!(split(Pattern::Qwen2, "a\n\nb"), ["a", "\n\n", "b"]);
    }

    #[test]
    fn qwen_pieces() {
        let q = Pattern::Qwen2;
        assert_eq!(split(q, "Hello world, it's 42!"), ["Hello", " world", ",", " it", "'s", " ", "4", "2", "!"]);
        assert_eq!(split(q, "I'M HE'LL 'Sx"), ["I", "'M", " HE", "'LL", " '", "Sx"]);
        assert_eq!(split(q, "a  b   \n\n  c  "), ["a", " ", " b", "   \n\n", " ", " c", "  "]);
        assert_eq!(split(q, "x\t\tfoo();\r\n"), ["x", "\t", "\tfoo", "();\r\n"]);
        assert_eq!(split(q, "Привет, 世界 🙂🙂 ok"), ["Привет", ",", " 世界", " 🙂🙂", " ok"]);
        assert_eq!(split(Pattern::Llama3, "12345.6"), ["123", "45", ".", "6"]);
    }

    #[test]
    fn gpt2_pieces() {
        let g = Pattern::Gpt2;
        assert_eq!(split(g, "Hello  world's 123 ..\n\nI'M"), ["Hello", " ", " world", "'s", " 123", " ..", "\n", "\n", "I", "'", "M"]);
        assert_eq!(split(g, " "), [" "]);
    }
}

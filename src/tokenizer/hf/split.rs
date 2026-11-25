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
}

const GPT2_REGEX: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
const QWEN2_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN35_REGEX: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const LLAMA3_REGEX: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// A character class predicate.
type CharClass = fn(char) -> bool;

/// Suffixes of English contractions, in pattern order.
const CONTRACTIONS: [&str; 7] = ["s", "t", "re", "ve", "m", "ll", "d"];

fn is_number(c: char) -> bool {
    c.is_numeric()
}

fn is_space(c: char) -> bool {
    c.is_whitespace()
}

fn is_newline(c: char) -> bool {
    matches!(c, '\r' | '\n')
}

/// `[^\s\p{L}\p{N}]`
fn is_other(c: char) -> bool {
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
fn run_max(s: &str, max: usize, pred: fn(char) -> bool) -> usize {
    s.chars().take(max).take_while(|&c| pred(c)).map(char::len_utf8).sum()
}

/// Byte length of the longest prefix of `s` whose characters satisfy `pred`.
fn run(s: &str, pred: fn(char) -> bool) -> usize {
    run_max(s, usize::MAX, pred)
}

fn nonzero(n: usize) -> Option<usize> {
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
fn space_prefixed(s: &str, pred: fn(char) -> bool) -> Option<usize> {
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
fn through_newline(s: &str) -> Option<usize> {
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

    /// Byte length of the match at the start of a non-empty `s`.
    fn match_len(self, s: &str) -> usize {
        let m = match self {
            Self::Gpt2 => contraction(s, false)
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
        Pieces { rest: text, pattern: self }
    }
}

/// Iterator over the pieces of [`Pattern::split`].
pub struct Pieces<'a> {
    rest: &'a str,
    pattern: Pattern,
}

impl<'a> Iterator for Pieces<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<&'a str> {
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

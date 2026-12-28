//! Pre-tokenizer chains of the Falcon family: Falcon3 and Falcon-E split runs
//! of punctuation off first and match every span between them on its own, so
//! that lookaheads end with the span.

use serde_json::Value;

use super::byte_level;
use super::split::{self, Pattern};
use super::unicode::{is_in, is_letter, is_mark};

const FALCON_E_REGEX: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
);

/// The characters that the `Punctuation` pre-tokenizer splits off (ASCII
/// punctuation and category `P` of the Unicode version it knows), listed by
/// `tokenizers` 0.22.
#[rustfmt::skip]
const PUNCTUATION: [(u32, u32); 156] = [
    (0x0021, 0x002F), (0x003A, 0x0040), (0x005B, 0x0060), (0x007B, 0x007E), (0x00A1, 0x00A1), (0x00A7, 0x00A7), (0x00AB, 0x00AB),
    (0x00B6, 0x00B7), (0x00BB, 0x00BB), (0x00BF, 0x00BF), (0x037E, 0x037E), (0x0387, 0x0387), (0x055A, 0x055F), (0x0589, 0x058A),
    (0x05BE, 0x05BE), (0x05C0, 0x05C0), (0x05C3, 0x05C3), (0x05C6, 0x05C6), (0x05F3, 0x05F4), (0x0609, 0x060A), (0x060C, 0x060D),
    (0x061B, 0x061B), (0x061E, 0x061F), (0x066A, 0x066D), (0x06D4, 0x06D4), (0x0700, 0x070D), (0x07F7, 0x07F9), (0x0830, 0x083E),
    (0x085E, 0x085E), (0x0964, 0x0965), (0x0970, 0x0970), (0x0AF0, 0x0AF0), (0x0DF4, 0x0DF4), (0x0E4F, 0x0E4F), (0x0E5A, 0x0E5B),
    (0x0F04, 0x0F12), (0x0F14, 0x0F14), (0x0F3A, 0x0F3D), (0x0F85, 0x0F85), (0x0FD0, 0x0FD4), (0x0FD9, 0x0FDA), (0x104A, 0x104F),
    (0x10FB, 0x10FB), (0x1360, 0x1368), (0x1400, 0x1400), (0x166D, 0x166E), (0x169B, 0x169C), (0x16EB, 0x16ED), (0x1735, 0x1736),
    (0x17D4, 0x17D6), (0x17D8, 0x17DA), (0x1800, 0x180A), (0x1944, 0x1945), (0x1A1E, 0x1A1F), (0x1AA0, 0x1AA6), (0x1AA8, 0x1AAD),
    (0x1B5A, 0x1B60), (0x1BFC, 0x1BFF), (0x1C3B, 0x1C3F), (0x1C7E, 0x1C7F), (0x1CC0, 0x1CC7), (0x1CD3, 0x1CD3), (0x2010, 0x2027),
    (0x2030, 0x2043), (0x2045, 0x2051), (0x2053, 0x205E), (0x207D, 0x207E), (0x208D, 0x208E), (0x2308, 0x230B), (0x2329, 0x232A),
    (0x2768, 0x2775), (0x27C5, 0x27C6), (0x27E6, 0x27EF), (0x2983, 0x2998), (0x29D8, 0x29DB), (0x29FC, 0x29FD), (0x2CF9, 0x2CFC),
    (0x2CFE, 0x2CFF), (0x2D70, 0x2D70), (0x2E00, 0x2E2E), (0x2E30, 0x2E42), (0x3001, 0x3003), (0x3008, 0x3011), (0x3014, 0x301F),
    (0x3030, 0x3030), (0x303D, 0x303D), (0x30A0, 0x30A0), (0x30FB, 0x30FB), (0xA4FE, 0xA4FF), (0xA60D, 0xA60F), (0xA673, 0xA673),
    (0xA67E, 0xA67E), (0xA6F2, 0xA6F7), (0xA874, 0xA877), (0xA8CE, 0xA8CF), (0xA8F8, 0xA8FA), (0xA8FC, 0xA8FC), (0xA92E, 0xA92F),
    (0xA95F, 0xA95F), (0xA9C1, 0xA9CD), (0xA9DE, 0xA9DF), (0xAA5C, 0xAA5F), (0xAADE, 0xAADF), (0xAAF0, 0xAAF1), (0xABEB, 0xABEB),
    (0xFD3E, 0xFD3F), (0xFE10, 0xFE19), (0xFE30, 0xFE52), (0xFE54, 0xFE61), (0xFE63, 0xFE63), (0xFE68, 0xFE68), (0xFE6A, 0xFE6B),
    (0xFF01, 0xFF03), (0xFF05, 0xFF0A), (0xFF0C, 0xFF0F), (0xFF1A, 0xFF1B), (0xFF1F, 0xFF20), (0xFF3B, 0xFF3D), (0xFF3F, 0xFF3F),
    (0xFF5B, 0xFF5B), (0xFF5D, 0xFF5D), (0xFF5F, 0xFF65), (0x10100, 0x10102), (0x1039F, 0x1039F), (0x103D0, 0x103D0),
    (0x1056F, 0x1056F), (0x10857, 0x10857), (0x1091F, 0x1091F), (0x1093F, 0x1093F), (0x10A50, 0x10A58), (0x10A7F, 0x10A7F),
    (0x10AF0, 0x10AF6), (0x10B39, 0x10B3F), (0x10B99, 0x10B9C), (0x11047, 0x1104D), (0x110BB, 0x110BC), (0x110BE, 0x110C1),
    (0x11140, 0x11143), (0x11174, 0x11175), (0x111C5, 0x111C9), (0x111CD, 0x111CD), (0x111DB, 0x111DB), (0x111DD, 0x111DF),
    (0x11238, 0x1123D), (0x112A9, 0x112A9), (0x114C6, 0x114C6), (0x115C1, 0x115D7), (0x11641, 0x11643), (0x1173C, 0x1173E),
    (0x12470, 0x12474), (0x16A6E, 0x16A6F), (0x16AF5, 0x16AF5), (0x16B37, 0x16B3B), (0x16B44, 0x16B44), (0x1BC9F, 0x1BC9F),
    (0x1DA87, 0x1DA8B),
];

/// Titlecase letters (`Lt`), which are neither lower- nor uppercase.
#[rustfmt::skip]
const TITLECASE: [(u32, u32); 10] = [
    (0x01C5, 0x01C5), (0x01C8, 0x01C8), (0x01CB, 0x01CB), (0x01F2, 0x01F2), (0x1F88, 0x1F8F), (0x1F98, 0x1F9F), (0x1FA8, 0x1FAF),
    (0x1FBC, 0x1FBC), (0x1FCC, 0x1FCC), (0x1FFC, 0x1FFC),
];

/// Letters with the property `Lowercase` that are not of category `Ll`:
/// ordinal indicators and modifier letters.
#[rustfmt::skip]
const LOWERCASE_NOT_LL: [(u32, u32); 25] = [
    (0x00AA, 0x00AA), (0x00BA, 0x00BA), (0x02B0, 0x02B8), (0x02C0, 0x02C1), (0x02E0, 0x02E4), (0x037A, 0x037A), (0x10FC, 0x10FC),
    (0x1D2C, 0x1D6A), (0x1D78, 0x1D78), (0x1D9B, 0x1DBF), (0x2071, 0x2071), (0x207F, 0x207F), (0x2090, 0x209C), (0x2C7C, 0x2C7D),
    (0xA69C, 0xA69D), (0xA770, 0xA770), (0xA7F2, 0xA7F4), (0xA7F8, 0xA7F9), (0xAB5C, 0xAB5F), (0xAB69, 0xAB69), (0x10780, 0x10780),
    (0x10783, 0x10785), (0x10787, 0x107B0), (0x107B2, 0x107BA), (0x1E030, 0x1E06D),
];

fn is_punctuation(c: char) -> bool {
    is_in(&PUNCTUATION, c)
}

/// `\p{Ll}`
fn is_lower(c: char) -> bool {
    c.is_lowercase() && is_letter(c) && !is_in(&LOWERCASE_NOT_LL, c)
}

/// `[\p{Lu}\p{Lt}]`
fn is_upper(c: char) -> bool {
    c.is_uppercase() && is_letter(c) || is_in(&TITLECASE, c)
}

/// `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`
fn is_head(c: char) -> bool {
    (is_letter(c) || is_mark(c)) && !is_lower(c)
}

/// `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`
fn is_tail(c: char) -> bool {
    (is_letter(c) || is_mark(c)) && !is_upper(c)
}

/// The pattern that the parts of a `Sequence` pre-tokenizer stand for, if it
/// is one of the Falcon chains.
pub(super) fn from_chain(parts: &[Value]) -> Option<Pattern> {
    let (punctuation, chain) = parts.split_first()?;
    if punctuation["type"] != "Punctuation" || punctuation["behavior"] != "Contiguous" {
        return None;
    }
    let bytes = |v: &Value, use_regex: bool| v["type"] == "ByteLevel" && v["add_prefix_space"] == false && v["use_regex"] == use_regex;
    let split = |v: &Value, regex: &str| {
        v["type"] == "Split" && v["behavior"] == "Isolated" && v["invert"] != true && v["pattern"]["Regex"] == regex
    };
    match chain {
        [b, d] if bytes(b, true) && d["type"] == "Digits" && d["individual_digits"] == true => Some(Pattern::Falcon3),
        // The last split changes nothing: `\p{N}` has isolated every digit.
        [s, b, d] if split(s, FALCON_E_REGEX) && bytes(b, false) && split(d, "[0-9]") => Some(Pattern::FalconE),
        _ => None,
    }
}

/// Whether `pattern` isolates the byte `b`: Falcon3 looks for digits after
/// mapping bytes to characters, where `\xB2` (`²`), `\xBC` (`¼`) and the like
/// are numeric wherever they occur in a UTF-8 sequence.
pub(super) fn isolates_byte(pattern: Pattern, b: u8) -> bool {
    pattern == Pattern::Falcon3 && byte_level::byte_char(b).is_numeric()
}

/// The pieces of `text`: spans with and without punctuation alternate, and
/// `match_len` gives the length of the piece at the start of a span.
pub(super) fn pieces(text: &str, match_len: impl Fn(&str) -> usize) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(first) = rest.chars().next() {
        let punctuation = is_punctuation(first);
        let (mut span, after) = rest.split_at(rest.find(|c| is_punctuation(c) != punctuation).unwrap_or(rest.len()));
        rest = after;
        while !span.is_empty() {
            let (piece, after) = span.split_at(match_len(span));
            out.push(piece);
            span = after;
        }
    }
    out
}

/// `H*T+` for the classes [`is_head`] and [`is_tail`].
fn capitalised(s: &str) -> Option<usize> {
    let heads = split::run(s, is_head);
    let tails = split::run(&s[heads..], is_tail);
    if tails > 0 {
        return Some(heads + tails);
    }
    // `H*` gives back characters until one that is also in `T` ends the match.
    s[..heads].char_indices().rev().find(|&(_, c)| is_tail(c)).map(|(i, c)| i + c.len_utf8())
}

/// `H+T*` where `H*T+` does not match: no tail can follow the heads.
fn heads(s: &str) -> Option<usize> {
    split::nonzero(split::run(s, is_head))
}

/// `[^\r\n\p{L}\p{N}]?` before `letters`.
fn prefixed(s: &str, letters: fn(&str) -> Option<usize>) -> Option<usize> {
    let c = s.chars().next()?;
    let prefix = (!split::is_newline(c) && !is_letter(c) && !split::is_number(c)).then_some(c.len_utf8());
    prefix.and_then(|n| Some(n + letters(&s[n..])?)).or_else(|| letters(s))
}

/// The first alternatives of Falcon-E's regex, up to the symbols.
pub(super) fn falcon_e_match(s: &str) -> Option<usize> {
    prefixed(s, capitalised)
        .or_else(|| prefixed(s, heads))
        .or_else(|| split::nonzero(split::run_max(s, 1, split::is_number)))
        .or_else(|| split::space_prefixed(s, split::is_other).map(|n| n + split::run(&s[n..], |c| split::is_newline(c) || c == '/')))
        .or_else(|| split::through_newline(s))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::{HfBpeTokenizer, Tokenizer};

    fn split(p: Pattern, s: &str) -> Vec<&str> {
        p.split(s).collect()
    }

    #[test]
    fn falcon_e_splits_before_capitals() {
        let e = Pattern::FalconE;
        assert_eq!(split(e, "camelCase HTTPServer aB"), ["camel", "Case", " HTTPServer", " a", "B"]);
        assert_eq!(split(e, "It's 42!"), ["It", "'", "s", " ", "4", "2", "!"]);
        assert_eq!(split(e, "a b\n\nc  "), ["a", " b", "\n\n", "c", "  "]);
        // The lookahead of `\s+(?!\S)` does not see the punctuation of the next span.
        assert_eq!(split(e, "a  (b"), ["a", "  ", "(", "b"]);
        // The heads give back what follows the last mark or caseless letter.
        assert_eq!(split(e, "A中BC"), ["A中", "BC"]);
        assert_eq!(split(e, "ǅa ǅ"), ["ǅa", " ǅ"]);
    }

    #[test]
    fn falcon3_isolates_punctuation_before_contractions() {
        let f = Pattern::Falcon3;
        assert_eq!(split(f, "it's 42 m²"), ["it", "'", "s", " 42", " m", "²"]);
        assert_eq!(split(f, "a.\n\nb"), ["a", ".", "\n", "\n", "b"]);
        assert!(isolates_byte(f, b'7') && isolates_byte(f, 0xB2) && !isolates_byte(f, b'a') && !isolates_byte(Pattern::FalconE, b'7'));
    }

    /// Token ids of `tokenizers` for both chains, with merges that reach
    /// across every boundary (see `tests/fixtures/gen_falcon_tokenizers.py`).
    #[test]
    fn token_ids_match_the_reference() {
        let mut fixture: Value = serde_json::from_str(include_str!("../../../tests/fixtures/falcon_tokenizers.json")).unwrap();
        for (name, pattern) in [("falcon3", Pattern::Falcon3), ("falcone", Pattern::FalconE)] {
            let chain = fixture["pre_tokenizers"][name].clone();
            assert_eq!(from_chain(chain["pretokenizers"].as_array().unwrap()), Some(pattern));
            fixture["tokenizer"]["pre_tokenizer"] = chain;
            let t = HfBpeTokenizer::from_tokenizer_json(&fixture["tokenizer"].to_string()).unwrap();
            for case in fixture["cases"].as_array().unwrap() {
                let text = case["text"].as_str().unwrap();
                let expected: Vec<u32> = serde_json::from_value(case[name].clone()).unwrap();
                assert_eq!(t.encode(text), expected, "{name}: {text:?}");
                assert_eq!(t.decode(&expected), text);
            }
        }
    }

    #[test]
    fn other_chains_are_not_mistaken_for_falcon() {
        let fixture: Value = serde_json::from_str(include_str!("../../../tests/fixtures/falcon_tokenizers.json")).unwrap();
        for name in ["falcon3", "falcone"] {
            let chain = fixture["pre_tokenizers"][name]["pretokenizers"].as_array().unwrap();
            for i in 0..chain.len() {
                let mut without = chain.clone();
                without.remove(i);
                assert_eq!(from_chain(&without), None, "{name} without part {i}");
            }
            let mut isolated = chain.clone();
            isolated[0]["behavior"] = "Isolated".into();
            assert_eq!(from_chain(&isolated), None);
        }
    }
}

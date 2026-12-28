use serde_json::{json, Value};

use super::*;
use crate::testing::TempDir;
use crate::tokenizer::AnyTokenizer;

const QWEN_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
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
    let merges: Vec<Value> = MERGES.iter().map(|m| if pair_merges { json!(m.split(' ').collect::<Vec<_>>()) } else { json!(m) }).collect();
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
    let (start, end, endx) = (t.token_id("<|im_start|>").unwrap(), t.token_id("<|im_end|>").unwrap(), t.token_id("<|im_end|>x").unwrap());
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
    // The chat template travels with the tokenizer (into `.trit` files), only when there is one.
    assert!(back.chat_template().is_none() && !json.contains("chat_template"));
    let with_template = AnyTokenizer::from(t.clone().with_chat_template(Some("{{ messages }}".into())));
    let back = AnyTokenizer::from_json(&with_template.to_json().unwrap()).unwrap();
    assert_eq!(back.chat_template(), Some("{{ messages }}"));

    let dir = TempDir::new("hf-tokenizer");
    let path = dir.file("tokenizer.json");
    std::fs::write(&path, fixture(qwen_pre_tokenizer(), true, false)).unwrap();
    let loaded = AnyTokenizer::load(&path).unwrap();
    assert_eq!(loaded.kind(), "hf");
    assert_eq!(loaded.encode(text), t.encode(text));
}

/// Falcon3 lists its newline, as the vocabulary spells it, among the added
/// tokens.
#[test]
fn added_tokens_spelled_in_bytes_decode_to_them() {
    let mut json: Value = serde_json::from_str(&fixture(qwen_pre_tokenizer(), true, false)).unwrap();
    let newline = json!({"id": 10, "content": "Ċ", "special": false, "normalized": false});
    json["added_tokens"].as_array_mut().unwrap().push(newline);
    let t = HfBpeTokenizer::from_tokenizer_json(&json.to_string()).unwrap();
    assert_eq!(t.encode("a\n"), [id(&t, "a"), 10]);
    assert_eq!(t.decode(&t.encode("a\nb <|im_end|>")), "a\nb <|im_end|>");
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

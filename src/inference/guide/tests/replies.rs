//! Whole replies under a schema or as tool calls, with and without bans.

use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{json, Value};

use super::super::*;
use crate::inference::json::Json;
use crate::inference::tools::{ReplyConstraint, ReplySpec, ResponseFormat, Tool, ToolChoice};
use crate::rng::splitmix64;
use crate::tokenizer::HfBpeTokenizer;

/// Ids of the merged tokens of [`tokenizer`].
const MERGED: std::ops::Range<u32> = 1000..1016;

/// The byte-level Qwen-like tokenizer with some merges.
fn tokenizer() -> HfBpeTokenizer {
    let mut v: Value = serde_json::from_str(&crate::testing::qwen_like_tokenizer_json()).unwrap();
    let merges = "\" }|\" :|\" ,|{ \"|t r|u e|tr ue|a b|ab c|b c|bc d|: \"|} }|\"} }|[ ]|, \"";
    for (id, merge) in MERGED.zip(merges.split('|')) {
        v["model"]["vocab"][merge.replace(' ', "")] = json!(id);
        v["model"]["merges"].as_array_mut().unwrap().push(json!(merge));
    }
    HfBpeTokenizer::from_tokenizer_json(&v.to_string()).unwrap()
}

/// A tokenizer that counts the bytes it is asked to encode.
struct Counting {
    inner: HfBpeTokenizer,
    encoded: AtomicUsize,
}

impl Tokenizer for Counting {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.encoded.fetch_add(text.len(), Ordering::Relaxed);
        self.inner.encode(text)
    }
    fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        self.inner.decode_bytes(ids)
    }
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    fn eos_id(&self) -> Option<u32> {
        self.inner.eos_id()
    }
}

/// A constraint that counts how often a completion is asked for.
struct Asked<'c> {
    inner: &'c mut dyn Constraint,
    completions: AtomicUsize,
}

impl Constraint for Asked<'_> {
    fn allows(&self, bytes: &[u8]) -> bool {
        self.inner.allows(bytes)
    }
    fn advance(&mut self, bytes: &[u8]) {
        self.inner.advance(bytes);
    }
    fn can_end(&self) -> bool {
        self.inner.can_end()
    }
    fn completion(&self) -> Option<Vec<u8>> {
        self.completions.fetch_add(1, Ordering::Relaxed);
        self.inner.completion()
    }
    fn completion_after(&self, bytes: &[u8]) -> Option<Vec<u8>> {
        self.completions.fetch_add(1, Ordering::Relaxed);
        self.inner.completion_after(bytes)
    }
}

/// How a run ended.
#[derive(Debug, Clone, Copy, PartialEq)]
enum End {
    Stop,
    Limit,
    /// No token could come next.
    Stuck,
}

#[derive(Debug)]
struct Run {
    text: String,
    tokens: usize,
    cut: bool,
    end: End,
}

fn banning(bans: &[u32]) -> SamplingConfig {
    SamplingConfig { logit_bias: bans.iter().map(|&t| (t, -100.0)).collect(), ..SamplingConfig::greedy() }
}

/// The greedy reply of a model whose logits at every step are `logits(step)`.
fn run(c: &mut dyn Constraint, tok: &dyn Tokenizer, bans: &[u32], budget: usize, logits: impl Fn(usize) -> Vec<f32>) -> Run {
    let eos = tok.eos_id().unwrap();
    let mut sampler = Sampler::new(banning(bans));
    let mut closing = Closing::new(sampler.config());
    let (mut ids, mut end) = (Vec::new(), End::Limit);
    while ids.len() < budget && end == End::Limit {
        let mut guide = Guide { constraint: &mut *c, tokenizer: tok };
        match guide.choose(&mut sampler, &logits(ids.len()), &[], budget - ids.len(), &mut closing, |t| t == eos) {
            Some(t) => {
                ids.push(t);
                end = if t == eos { End::Stop } else { End::Limit };
            }
            None => end = End::Stuck,
        }
    }
    let text = ids.iter().copied().filter(|&t| t != eos).collect::<Vec<_>>();
    Run { text: tok.decode(&text), tokens: ids.len(), cut: closing.cut, end }
}

/// Logits of a model that wants the tokens of `script` in turn, then to end.
fn wants(tok: &dyn Tokenizer, script: &str) -> impl Fn(usize) -> Vec<f32> {
    let (script, eos) = (tok.encode(script), tok.eos_id().unwrap());
    move |step| {
        let mut l = vec![0.0; MERGED.end as usize];
        l[eos as usize] = 5.0;
        l[script.get(step).copied().unwrap_or(eos) as usize] = 10.0;
        l
    }
}

/// Logits of a model that likes the characters of `order`, the first one most.
fn likes(tok: &dyn Tokenizer, order: &str) -> impl Fn(usize) -> Vec<f32> {
    let mut l = vec![0.0; MERGED.end as usize];
    l[tok.eos_id().unwrap() as usize] = 90.0;
    order.chars().enumerate().for_each(|(i, c)| l[one(tok, c)] = 80.0 - i as f32);
    move |_| l.clone()
}

/// The token of `c`.
fn one(tok: &dyn Tokenizer, c: char) -> usize {
    tok.encode(&c.to_string())[0] as usize
}

fn following(schema: &Value) -> ReplyConstraint {
    stopping(schema, &[])
}

/// A reply that follows `schema` and ends at `stops`.
fn stopping(schema: &Value, stops: &[&str]) -> ReplyConstraint {
    let format = ResponseFormat::Json { schema: Some(Json::from_value(schema)) };
    let stops = stops.iter().map(|s| s.to_string()).collect();
    ReplyConstraint::new(ReplySpec::new(&[], &ToolChoice::None, true, &format, false, stops).unwrap().unwrap())
}

/// The shortest value of `schema`.
fn completion(schema: &Value) -> String {
    String::from_utf8(following(schema).completion().unwrap()).unwrap()
}

#[test]
fn a_ban_on_the_newline_leaves_tool_calls_alone() {
    let tok = tokenizer();
    let parameters = json!({ "type": "object", "properties": { "city": { "type": "string" } }, "required": ["city"] });
    let tools = [Tool { name: "now".into(), parameters, rendered: String::new() }];
    let call = r#"<tool_call>{"name": "now", "arguments": {"city": "Paris"}}</tool_call>"#;
    let newline = one(&tok, '\n') as u32;
    for choice in [ToolChoice::Auto, ToolChoice::Required] {
        let spec = ReplySpec::new(&tools, &choice, true, &ResponseFormat::Text, false, vec![]).unwrap().unwrap();
        for bans in [&[][..], &[newline]] {
            let reply = |budget| run(&mut ReplyConstraint::new(spec.clone()), &tok, bans, budget, wants(&tok, call));
            let whole = reply(4000);
            assert_eq!((whole.text.as_str(), whole.cut, whole.end), (call, false, End::Stop));
            // Near the limit the server closes it.
            let short = reply(whole.tokens - 3);
            assert!(short.cut && short.text.starts_with("<tool_call>{") && short.text.ends_with("\"}}</tool_call>"), "{short:?}");
        }
    }
}

/// A tool with a required and an optional string, neither of them empty.
fn note() -> Tool {
    let text = json!({ "type": "string", "minLength": 1 });
    let parameters =
        json!({ "type": "object", "properties": { "city": text, "note": text }, "required": ["city"], "additionalProperties": false });
    Tool { name: "now".into(), parameters, rendered: String::new() }
}

/// The reply of a model that wants to write `script`, a call of [`note`], if it likes.
fn calling(tok: &dyn Tokenizer, bans: &[u32], budget: usize, script: &str) -> Run {
    let spec = ReplySpec::new(&[note()], &ToolChoice::Auto, true, &ResponseFormat::Text, false, vec![]).unwrap().unwrap();
    run(&mut ReplyConstraint::new(spec), tok, bans, budget, wants(tok, script))
}

#[test]
fn a_ban_on_the_filler_leaves_strings_with_a_least_length_alone() {
    let tok = tokenizer();
    let bans = [one(&tok, '_') as u32, one(&tok, 'a') as u32];
    let full = r#"{"city": "x", "note": "y"}"#;
    let r = run(&mut following(&note().parameters), &tok, &bans, 4000, wants(&tok, full));
    assert_eq!((r.text.as_str(), r.cut, r.end), (full, false, End::Stop));
    // Near the limit they are filled with a character that can be written.
    for start in ["{\"", r#"{"city":"x","note"#] {
        let r = run(&mut following(&note().parameters), &tok, &bans, tok.encode(start).len() + 12, wants(&tok, start));
        let v: Value = serde_json::from_str(&r.text).unwrap_or_else(|e| panic!("{e}: {r:?}"));
        assert!(r.cut && v.as_object().unwrap().values().all(|s| !s.as_str().unwrap().is_empty()), "{r:?}");
    }
}

#[test]
fn a_banned_brace_is_written_with_what_follows_it() {
    let tok = tokenizer();
    let brace = one(&tok, '{') as u32;
    // The braces of the call come with the quote after them.
    let call = r#"<tool_call>{"name": "now", "arguments": {"city": "x"}}</tool_call>"#;
    for budget in [4000, tok.encode(call).len() + 1] {
        let r = calling(&tok, &[brace], budget, call);
        assert_eq!((r.text.as_str(), r.end), (call, End::Stop), "{budget}");
    }
    // Without that token no call can be written, nor started.
    let r = calling(&tok, &[brace, tok.encode("{\"")[0]], 4000, call);
    assert!(!r.text.contains("<tool_call>"), "{r:?}");
}

#[test]
fn a_stop_string_in_the_shortest_completion_rules_out_nothing_else() {
    let tok = tokenizer();
    let schema = json!({ "type": "object", "properties": { "a": { "type": "string" }, "b": { "type": "integer" },
                         "c": { "type": "array", "items": { "type": "integer" } } }, "required": ["a", "b"], "additionalProperties": false });
    let full = r#"{"a":"abc","b":37,"c":[1]}"#;
    for stop in ["0", "[]", "\"\"", "\"b\":0"] {
        let reply = |script: &str, budget| run(&mut stopping(&schema, &[stop]), &tok, &[], budget, wants(&tok, script));
        for budget in [4000, tok.encode(full).len() + 1] {
            let r = reply(full, budget);
            assert_eq!((r.text.as_str(), r.cut, r.end), (full, false, End::Stop), "{stop}, {budget}");
        }
        // Near the limit the reply is closed without the stop string.
        let r = reply(&format!("{{\"a\":\"{}", "x".repeat(100)), 40);
        assert!(r.cut && r.end == End::Stop && !r.text.contains(stop), "{stop}: {r:?}");
        assert!(serde_json::from_str::<Value>(&r.text).unwrap()["b"].is_i64(), "{stop}: {r:?}");
    }
}

#[test]
fn a_reply_of_just_the_tokens_there_are_is_not_cut() {
    let tok = tokenizer();
    let words = ["\u{433}\u{43E}\u{440}\u{43E}\u{434}", "\u{4F4F}\u{6240}", "the bcd of abc, true"];
    let strings: serde_json::Map<String, Value> = words.iter().map(|w| (w.repeat(5), json!({ "type": "string" }))).collect();
    let keys: Vec<&String> = strings.keys().collect();
    let object = json!({ "type": "object", "properties": strings, "required": keys, "additionalProperties": false });
    // Texts without a place to split them: `bcd` and `true` are tokens.
    let consts = [words[0].repeat(20), words[1].repeat(200), "bcd".repeat(1000), "true".repeat(501), "the bcd abc ".repeat(20)];
    for schema in consts.map(|text| json!({ "const": text })).iter().chain([&object]) {
        let shortest = completion(schema);
        let needed = tok.encode(&shortest).len() + 1;
        let least = Spelling::new(&banning(&[])).whole(&tok, shortest.as_bytes()).unwrap() + 1;
        assert_eq!(least, needed);
        let r = run(&mut following(schema), &tok, &[], needed, wants(&tok, &shortest));
        assert_eq!((r.text.as_str(), r.cut, r.end), (shortest.as_str(), false, End::Stop));
        // A model that wants something else is made to write it in the same room.
        let r = run(&mut following(schema), &tok, &[], needed, likes(&tok, " bt\u{43E}"));
        assert_eq!((r.text.as_str(), r.end), (shortest.as_str(), End::Stop));
    }
    // Longer strings than the shortest ones, up to the last token.
    let full = completion(&object).replacen("\"\"", "\"\u{41C}\u{43E}\u{441}\u{43A}\u{432}\u{430}\"", 1);
    let r = run(&mut following(&object), &tok, &[], tok.encode(&full).len() + 1, wants(&tok, &full));
    assert_eq!((r.text.as_str(), r.cut, r.end), (full.as_str(), false, End::Stop));
}

#[test]
fn a_banned_character_is_written_byte_by_byte() {
    let mut v: Value = serde_json::from_str(&crate::testing::qwen_like_tokenizer_json()).unwrap();
    // `\u{44F}` (D1 8F) as one token.
    v["model"]["vocab"]["\u{D1}\u{131}"] = json!(MERGED.start);
    v["model"]["merges"].as_array_mut().unwrap().push(json!("\u{D1} \u{131}"));
    let tok = HfBpeTokenizer::from_tokenizer_json(&v.to_string()).unwrap();
    assert_eq!(tok.encode("\u{44F}"), [MERGED.start]);
    let byte = |b: u8| (0..tok.vocab_size() as u32).find(|&t| tok.decode_bytes(&[t]) == [b]).unwrap();
    let schema = json!({ "enum": ["ok", "x\u{44F}"] });
    let reply = |bans: &[u32], budget| {
        let r = run(&mut following(&schema), &tok, bans, budget, |step| {
            let mut l = vec![0.0; MERGED.end as usize];
            l[one(&tok, '"')] = 9.0;
            l[['"', 'x', '\u{44F}'].get(step).map_or(tok.eos_id().unwrap() as usize, |&c| one(&tok, c))] = 10.0;
            l
        });
        (r.text, r.end)
    };
    for budget in [100, 6] {
        assert_eq!(reply(&[MERGED.start], budget), ("\"x\u{44F}\"".into(), End::Stop));
    }
    // Without one of its bytes the character is not begun.
    for b in [0xD1, 0x8F] {
        assert_eq!(reply(&[MERGED.start, byte(b)], 100), ("\"ok\"".into(), End::Stop));
    }
}

#[test]
fn a_token_ruled_out_by_a_ban_is_not_cut_by_the_budget() {
    let tok = tokenizer();
    let bans = [one(&tok, '!') as u32];
    let reply = |schema: Value, order: &str, budget: usize| {
        let r = run(&mut following(&schema), &tok, &bans, budget, likes(&tok, order));
        (r.text, r.cut, r.end)
    };
    // `a!` cannot be written: the model writes its next choice, whatever the budget...
    for budget in [100, 6, 4] {
        assert_eq!(reply(json!({ "enum": ["a!", "c"] }), "\"!ac", budget), ("\"c\"".into(), false, End::Stop), "{budget}");
    }
    // ...unless that is what does not fit.
    let three = json!({ "enum": ["a!", "bbbbbbbbbbbb", "c"] });
    assert_eq!(reply(three.clone(), "\"!abc", 100), ("\"bbbbbbbbbbbb\"".into(), false, End::Stop));
    for budget in [14, 6, 4] {
        assert_eq!(reply(three.clone(), "\"!abc", budget), ("\"c\"".into(), true, End::Stop), "{budget}");
    }
}

#[test]
fn characters_of_several_tokens_are_not_cut() {
    let tok = tokenizer();
    let names: Vec<String> = (0..100).map(|i| format!("abc{i:02}")).collect();
    let mut props: serde_json::Map<String, Value> = names.iter().map(|n| (n.clone(), json!({ "type": "boolean" }))).collect();
    props.insert("a".into(), json!({ "type": "string" }));
    let required: Vec<&String> = props.keys().collect();
    let schema = json!({ "type": "object", "required": required, "properties": props, "additionalProperties": false });
    let members: String = names.iter().map(|n| format!(",\"{n}\":true")).collect();
    let full = format!("{{\"a\":\"I like it \u{1F980}\u{1F980} \u{44F}\"{members}}}");
    let needed = tok.encode(&full).len() + 1;
    // Far more bytes to come than tokens left.
    assert!(needed + 10 < members.len());
    for budget in [4000, needed + 10] {
        let r = run(&mut following(&schema), &tok, &[], budget, wants(&tok, &full));
        assert_eq!((r.text.as_str(), r.cut, r.end), (full.as_str(), false, End::Stop), "{budget}");
    }
}

#[test]
fn an_output_that_cannot_go_on_is_stuck() {
    let tok = tokenizer();
    let r = run(&mut following(&json!({ "const": "a!" })), &tok, &[one(&tok, '!') as u32], 100, likes(&tok, "\"!a"));
    assert_eq!((r.text.as_str(), r.cut, r.end), ("\"a", false, End::Stuck));
}

#[test]
fn a_long_completion_is_spelled_once() {
    let tok = Counting { inner: tokenizer(), encoded: AtomicUsize::new(0) };
    let names: Vec<String> = (0..1500).map(|i| format!("property number {i}")).collect();
    let props: serde_json::Map<String, Value> = names.iter().map(|n| (n.clone(), json!({ "type": "boolean" }))).collect();
    let schema = json!({ "type": "object", "properties": { "a": { "type": "string" }, "b": { "type": "object", "properties": props, "required": names } },
                         "required": ["a", "b"], "additionalProperties": false });
    let mut c = following(&schema);
    let size = c.completion().unwrap().len();
    assert!(size > 30_000);
    let reply = format!("{{\"a\":\"{}", "x".repeat(60));
    // Banned, met in no completion.
    let r = run(&mut c, &tok, &[one(&tok, 'Z') as u32], 60, wants(&tok.inner, &reply));
    assert_eq!((r.end, r.cut), (End::Limit, true));
    let encoded = tok.encoded.load(Ordering::Relaxed);
    assert!(encoded < 2 * size, "{encoded} bytes encoded for a completion of {size}");
}

#[test]
fn few_completions_are_looked_at_for_a_token() {
    let tok = tokenizer();
    // Any character may come next in the key, but only the least likely one
    // does not lead to a value that is banned.
    let schema = json!({ "type": "object", "properties": { "ok": { "const": 1 } }, "additionalProperties": { "const": "!" } });
    let mut c = following(&schema);
    c.advance(b"{\"");
    let mut asked = Asked { inner: &mut c, completions: AtomicUsize::new(0) };
    let r = run(&mut asked, &tok, &[one(&tok, '!') as u32], 1, |_| {
        let mut l = vec![0.0; MERGED.end as usize];
        l[one(&tok, 'o')] = -5.0;
        l
    });
    assert_eq!(r.text, "o");
    let completions = asked.completions.load(Ordering::Relaxed);
    assert!(completions <= MOST_REFUSED + 3, "{completions}");
}

#[test]
fn random_models_and_bans_keep_the_rules() {
    let tok = tokenizer();
    let eos = tok.eos_id().unwrap();
    let schemas = [
        json!({ "type": "object", "properties": { "abcd": { "type": "string" }, "n": { "type": "integer" } }, "required": ["abcd"],
                "additionalProperties": false }),
        json!({ "type": "object", "properties": { "a": { "enum": ["abc", "abcd", "true", "x"] },
                "b": { "type": "array", "items": { "type": "boolean" }, "minItems": 2 } }, "required": ["a", "b"], "additionalProperties": false }),
        json!({ "type": "object", "additionalProperties": { "type": ["string", "null"] } }),
        json!({ "anyOf": [{ "enum": ["abcd", "bcd"] }, { "type": "array", "items": { "type": "integer" } },
                { "type": "object", "properties": { "ab": { "const": "bc" } }, "required": ["ab"] }] }),
        json!({ "type": "object", "properties": { "a": { "type": "string", "minLength": 3 }, "b": { "type": "string", "minLength": 1 } },
                "required": ["a"] }),
    ];
    let mut useful: Vec<u32> = "\"{}[]:,0123abcdetrufalsnx_".chars().map(|c| one(&tok, c) as u32).collect();
    useful.extend(MERGED);
    let seeds = std::env::var("SEEDS").map_or(2000, |s| s.parse().unwrap());
    let (mut cuts, mut early) = (0, 0);
    for seed in 0..seeds {
        let random = |x: u64, below: usize| (splitmix64(seed, x) % below as u64) as usize;
        let bans: Vec<u32> = (0..random(1, 5)).map(|i| useful[random(10 + i as u64, useful.len())]).collect();
        let schema = &schemas[random(2, schemas.len())];
        let c = following(schema);
        let logits = |step: usize| {
            let mut l = vec![-50.0; MERGED.end as usize];
            for &t in &useful {
                l[t as usize] = random(1000 * (step as u64 + 1) + u64::from(t), 1000) as f32 / 100.0;
            }
            l[eos as usize] = 5.0;
            l
        };
        let budget = 3 + random(3, 40);
        let free = run(&mut c.clone(), &tok, &bans, 300, logits);
        let reply = run(&mut c.clone(), &tok, &bans, budget, logits);
        let what = format!(
            "seed {seed}, bans {:?}, budget {budget}: {reply:?}, free {free:?}",
            bans.iter().map(|&t| tok.decode(&[t])).collect::<Vec<_>>()
        );
        // A reply is cut unless it is the one of a larger budget.
        if reply.end == End::Stop && free.end == End::Stop && !free.cut {
            let differs = free.tokens > budget || reply.text != free.text;
            assert!(reply.cut || !differs, "{what}");
            // Around a banned token the completion may be counted with a token
            // more than the model takes.
            assert!(!reply.cut || differs || !bans.is_empty(), "{what}");
            early += usize::from(reply.cut && !differs);
            cuts += usize::from(reply.cut);
        }
        // What could be completed at the start is.
        let needed = Spelling::new(&banning(&bans)).count(&tok, &c.completion().unwrap());
        if needed.is_some_and(|n| n < budget) {
            assert!(serde_json::from_str::<Value>(&reply.text).is_ok() && reply.end != End::Stuck, "{what}");
        }
        assert!(needed.is_none() || free.end != End::Stuck, "{what}");
    }
    assert!(cuts > 0 && early * 1000 < seeds as usize, "{cuts} replies cut, {early} of them too early");
}

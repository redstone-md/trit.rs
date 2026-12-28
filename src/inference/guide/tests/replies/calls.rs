//! Tool calls in both formats.

use std::sync::Arc;

use super::*;
use crate::inference::grammar::{JsonMachine, Schema};
use crate::inference::tools::{CallGrammar, ParsedReply, ReplyParser};
use crate::inference::ReasoningSplitter;

/// The constraint on a reply that may call `tool`.
fn may_call(tool: Tool, format: CallFormat) -> ReplyConstraint {
    ReplyConstraint::new(ReplySpec::new(&[tool], &ToolChoice::Auto, true, &ResponseFormat::Text, format, false, vec![]).unwrap().unwrap())
}

/// The reply of a model that wants to write `script`, a call of [`note`], if it likes.
fn calling(tok: &dyn Tokenizer, format: CallFormat, bans: &[u32], budget: usize, script: &str) -> Run {
    run(&mut may_call(note(), format), tok, bans, budget, wants(tok, script))
}

/// The arguments of the only call of a reply in the XML format, if they fit
/// the parameters of `tool`.
fn given(tool: &Tool, text: &str) -> Option<Value> {
    let calls = CallGrammar::new(CallFormat::QwenXml, &[tool], &[]).unwrap();
    let parser = ReplyParser::new(ReasoningSplitter::new(false), true).reading(Some(&calls));
    let reply = ParsedReply::parse(parser, text);
    let [(_, name, arguments)] = &reply.calls[..] else { return None };
    let mut m = JsonMachine::new(Arc::new(Schema::compile(&tool.parameters).unwrap()));
    let fits = name == &tool.name && m.feed(arguments.as_bytes()) && m.is_complete();
    fits.then(|| serde_json::from_str(arguments).unwrap())
}

#[test]
fn a_banned_brace_is_written_with_what_follows_it() {
    let tok = tokenizer();
    let brace = one(&tok, '{') as u32;
    // The braces of the call come with the quote after them.
    let call = r#"<tool_call>{"name": "now", "arguments": {"city": "x"}}</tool_call>"#;
    for budget in [4000, tok.encode(call).len() + 1] {
        let r = calling(&tok, CallFormat::Hermes, &[brace], budget, call);
        assert_eq!((r.text.as_str(), r.end), (call, End::Stop), "{budget}");
    }
    // Without that token no call can be written, nor started.
    let r = calling(&tok, CallFormat::Hermes, &[brace, tok.encode("{\"")[0]], 4000, call);
    assert!(!r.text.contains("<tool_call>"), "{r:?}");
}

/// A lone `<` where only `</function>` or `</tool_call>` can follow would
/// break a tag off as models never do.
#[test]
fn closing_tags_are_begun_with_the_token_models_use() {
    let tok = tokenizer();
    let parameters = json!({ "type": "object", "properties": { "city": { "type": "string" } }, "additionalProperties": false });
    let tools = [Tool { name: "now".into(), parameters, rendered: String::new() }];
    let spec = ReplySpec::new(&tools, &ToolChoice::Auto, true, &ResponseFormat::Text, CallFormat::QwenXml, false, vec![]).unwrap().unwrap();
    let (lone, begun) = (one(&tok, '<') as u32, tok.encode("</")[0]);
    let function = "<tool_call>\n<function=now>\n";
    let given = format!("{function}<parameter=city>\nParis\n</parameter>\n");
    let ended = format!("{given}</function>\n");
    let tag = tok.encode("</tool_call>")[0];
    // Before a parameter it is the start of its tag, and with bans on the others there is no choice.
    let cases = [
        (function, &[][..], lone),
        (&given, &[], begun),
        (&ended, &[], begun),
        (&given, &[begun], lone),
        (&ended, &[begun], tag),
        (&ended, &[begun, tag], lone),
    ];
    for (text, bans, want) in cases {
        let mut c = ReplyConstraint::new(spec.clone());
        c.advance(text.as_bytes());
        let mut sampler = Sampler::new(banning(bans));
        let mut logits = likes(&tok, "<")(0);
        logits[begun as usize] = 70.0;
        let mut closing = Closing::new(sampler.config());
        let mut guide = Guide { constraint: &mut c, tokenizer: &tok };
        assert_eq!(guide.choose(&mut sampler, &logits, &[], 4000, &mut closing, |_| false), Some(want), "{text:?} {bans:?}");
    }
}

#[test]
fn a_banned_angle_bracket_is_written_with_what_follows_it() {
    let tok = tokenizer();
    let (lone, function) = (one(&tok, '<') as u32, tok.encode("<f")[0]);
    let call = "<tool_call>\n<function=now>\n<parameter=city>\nx\n</parameter>\n</function>\n</tool_call>";
    for budget in [4000, tok.encode(call).len() + 1] {
        let r = calling(&tok, CallFormat::QwenXml, &[lone], budget, call);
        assert_eq!((r.text.as_str(), r.cut, r.end), (call, false, End::Stop), "{budget}");
    }
    // Near the limit it is closed so.
    let r = calling(&tok, CallFormat::QwenXml, &[lone], tok.encode(call).len() + 2, &call.replace("x\n", "xxxxxx\n"));
    assert!(r.cut && r.end == End::Stop && given(&note(), &r.text).is_some(), "{r:?}");
    // Without `<f` no call can be written, nor started.
    let r = calling(&tok, CallFormat::QwenXml, &[lone, function], 4000, call);
    assert!(!r.text.contains("<tool_call>"), "{r:?}");
}

#[test]
fn bans_leave_the_values_of_xml_calls_alone() {
    let tok = tokenizer();
    let text = json!({ "type": "string", "minLength": 2 });
    let object = json!({ "type": "object", "properties": { "k": text }, "required": ["k"], "additionalProperties": false });
    let parameters = json!({ "type": "object", "properties": { "s": text, "o": object }, "required": ["s"] });
    let tool = Tool { name: "now".into(), parameters, rendered: String::new() };
    let bans = ['_', '{'].map(|c| one(&tok, c) as u32);
    let reply = |script: &str, budget| run(&mut may_call(tool.clone(), CallFormat::QwenXml), &tok, &bans, budget, wants(&tok, script));
    let start = "<tool_call>\n<function=now>\n";
    let s = format!("{start}<parameter=s>\nxy\n</parameter>\n");
    let full = format!("{s}<parameter=o>\n{{\"k\": \"xy\"}}\n</parameter>\n</function>\n</tool_call>");
    let r = reply(&full, 4000);
    assert_eq!((r.text.as_str(), r.cut, r.end), (full.as_str(), false, End::Stop));
    // Near the limit strings are filled with a character that can be
    // written, inside JSON and in the name of a parameter, too.
    let filled = [
        (start.to_string(), json!({ "s": "aa" })),
        (format!("{start}<parameter=s>\nx"), json!({ "s": "xa" })),
        (format!("{s}<parameter=o>\n"), json!({ "s": "xy", "o": { "k": "aa" } })),
        (format!("{s}<parameter=o>\n{{\"k\":\"x"), json!({ "s": "xy", "o": { "k": "xa" } })),
        (format!("{s}<parameter="), json!({ "s": "xy", "a": "" })),
    ];
    for (script, want) in filled {
        let mut c = may_call(tool.clone(), CallFormat::QwenXml);
        c.advance(script.as_bytes());
        // Also if told so in the middle of a call.
        c.fill_with(b'a');
        let rest = String::from_utf8(c.completion().unwrap()).unwrap();
        assert_eq!(given(&tool, &format!("{script}{rest}")), Some(want), "{script:?} then {rest:?}");
        let r = reply(&script, tok.encode(&script).len() + tok.encode(&rest).len() + 1);
        assert!(given(&tool, &r.text).is_some() && r.cut && r.end == End::Stop, "{script:?}: {r:?}");
    }
}

#[test]
fn random_models_and_bans_make_valid_xml_calls() {
    let tok = tokenizer();
    let eos = tok.eos_id().unwrap();
    let text = |n: usize| json!({ "type": "string", "minLength": n });
    let schemas = [
        json!({ "type": "object", "properties": { "a": text(3), "b": text(1) }, "required": ["a"] }),
        json!({ "type": "object", "properties": { "a": { "type": ["integer", "string"], "minLength": 2 },
                "b": { "type": "array", "items": text(2), "minItems": 1 } }, "required": ["b"], "additionalProperties": text(1) }),
        json!({ "type": "object", "properties": { "a": { "type": "object", "properties": { "b": text(1) }, "required": ["b"] },
                "b": { "enum": ["abc", "true", 1] } }, "required": ["a"], "additionalProperties": false }),
    ];
    let mut useful: Vec<u32> = "\"{}[]:,<>/=\n01abcdefnoprstux_".chars().map(|c| one(&tok, c) as u32).collect();
    useful.extend(MERGED);
    let (mut held, mut filled) = (0, 0);
    for seed in 0..800 {
        let random = |x: u64, below: usize| (splitmix64(seed, x) % below as u64) as usize;
        let bans: Vec<u32> = (0..random(1, 4)).map(|i| useful[random(10 + i as u64, useful.len())]).collect();
        let tool = Tool { name: "f".into(), parameters: schemas[random(2, schemas.len())].clone(), rendered: String::new() };
        let mut c = may_call(tool.clone(), CallFormat::QwenXml);
        c.advance(b"<tool_call>\n");
        let logits = |step: usize| {
            let mut l = vec![-50.0; MERGED.end as usize];
            for &t in &useful {
                l[t as usize] = random(1000 * (step as u64 + 1) + u64::from(t), 1000) as f32 / 100.0;
            }
            l[eos as usize] = 5.0;
            l
        };
        let mut spelling = Spelling::new(&banning(&bans));
        let mut filling = c.clone();
        filling.fill_with(spelling.filler(&tok));
        let budget = 40 + random(3, 80);
        let reply = run(&mut c, &tok, &bans, budget, logits);
        let what =
            || format!("seed {seed}, bans {:?}, budget {budget}: {reply:?}", bans.iter().map(|&t| tok.decode(&[t])).collect::<Vec<_>>());
        // What could be completed at the start is.
        if spelling.count(&tok, &filling.completion().unwrap()).is_some_and(|n| n < budget) {
            let whole = format!("<tool_call>\n{}", reply.text);
            assert!(reply.end == End::Stop && given(&tool, &whole).is_some(), "{}", what());
            held += 1;
            filled += usize::from(bans.contains(&(one(&tok, '_') as u32)));
        }
    }
    assert!(held > 300 && filled > 5, "{held} calls held, {filled} without the filler");
}

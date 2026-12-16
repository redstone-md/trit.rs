//! Several choices per request and the log-probabilities of their tokens.

use std::ops::Range;

use serde_json::{json, Value};

use super::super::listing::TokenSpans;
use super::*;

fn spelled(text: &str, logprob: f32, top: &[(&str, f32)]) -> SpelledToken {
    let top = top.iter().map(|&(t, l)| spelled(t, l, &[])).collect();
    SpelledToken { text: text.into(), bytes: text.as_bytes().to_vec(), logprob, top }
}

/// A token of `bytes`, spelled on its own as the server spells it.
fn token_of(bytes: &[u8], logprob: f32) -> SpelledToken {
    SpelledToken { text: String::from_utf8_lossy(bytes).into_owned(), bytes: bytes.to_vec(), logprob, top: Vec::new() }
}

/// The tokens of `tokens`, whose text starts at `start`, that spell any of `shown`.
fn shown(tokens: &[SpelledToken], start: usize, shown: &[Range<usize>]) -> Vec<SpelledToken> {
    TokenListing::new(start).list(tokens, shown).into_iter().map(|l| l.token.clone()).collect()
}

/// `tokens` listed for all of their text.
fn all(tokens: &[SpelledToken]) -> Vec<Listed<'_>> {
    TokenListing::new(0).list(tokens, std::slice::from_ref(&(0..usize::MAX)))
}

#[test]
fn logprobs_take_the_openai_shapes() {
    let tokens = [spelled("Hé", -0.5, &[("Hé", -0.5), ("Ho", -1.5)]), spelled("!", -0.25, &[("!", -0.25), (".", -2.0)])];
    assert_eq!(chat_logprobs(None), Value::Null);
    assert_eq!(
        chat_logprobs(Some(&all(&tokens)))["content"][0],
        json!({
            "token": "Hé", "logprob": -0.5, "bytes": [72, 195, 169],
            "top_logprobs": [{ "token": "Hé", "logprob": -0.5, "bytes": [72, 195, 169] }, { "token": "Ho", "logprob": -1.5, "bytes": [72, 111] }],
        })
    );
    assert_eq!(
        text_logprobs(Some(&all(&tokens)), "Hé!", 0, 0),
        json!({
            "tokens": ["Hé", "!"], "token_logprobs": [-0.5, -0.25],
            "top_logprobs": [{ "Hé": -0.5, "Ho": -1.5 }, { "!": -0.25, ".": -2.0 }], "text_offset": [0, 2],
        })
    );
    // Alternatives spelled alike (pieces of characters) keep the most likely one's log-probability.
    let pieces = [spelled("\u{FFFD}", -0.25, &[("\u{FFFD}", -0.25), ("b", -0.5), ("\u{FFFD}", -3.0)])];
    assert_eq!(text_logprobs(Some(&all(&pieces)), "\u{FFFD}", 0, 0)["top_logprobs"], json!([{ "\u{FFFD}": -0.25, "b": -0.5 }]));
}

#[test]
fn several_choices_share_one_response() {
    let mut done = [finished("a"), finished("b")];
    done[1].logprobs = Some(vec![spelled("b", -1.0, &[])]);
    let total = Finished::total(&done);
    assert_eq!((total.prompt_tokens, total.completion_tokens), (10, 6));
    let mut dialects = [0, 1].map(|i| ChatDialect::new(meta(), ReasoningSplitter::new(false), CallStyle::None, false).with_index(i));
    let choices = dialects.iter_mut().zip(&done).map(|(d, f)| d.choice(f)).collect();
    let body = dialects[0].respond(choices, &total);
    let choices = body["choices"].as_array().unwrap();
    assert_eq!(
        choices.iter().map(|c| (&c["index"], &c["message"]["content"])).collect::<Vec<_>>(),
        [(&json!(0), &json!("a")), (&json!(1), &json!("b"))]
    );
    assert_eq!((&choices[0]["logprobs"], &choices[1]["logprobs"]["content"][0]["token"]), (&Value::Null, &json!("b")));
    assert_eq!(body["usage"]["total_tokens"], 16);
    // Streamed, each choice's chunks carry its index, and its text the log-probabilities of its tokens.
    let chunks = stream(&mut dialects[1], &done[1], 1);
    assert_eq!(
        (&chunks[0]["choices"][0]["index"], &chunks[0]["choices"][0]["logprobs"]["content"][0]["logprob"]),
        (&json!(1), &json!(-1.0))
    );
    let mut text = TextDialect::new(meta(), true).with_index(1);
    let chunks = stream(&mut text, &done[1], 1);
    assert_eq!((&chunks[0]["choices"][0]["index"], &chunks[0]["choices"][0]["logprobs"]["tokens"]), (&json!(1), &json!(["b"])));
    assert_eq!(text.usage(&total).unwrap()["usage"]["total_tokens"], 16);
}

/// `text` spelled by `tokens` (with log-probabilities `-i`), as a finished choice.
fn spelled_choice(tokens: &[&str], text: &str) -> Finished {
    let spelled = tokens.iter().enumerate().map(|(i, t)| spelled(t, -(i as f32), &[])).collect();
    Finished { logprobs: Some(spelled), ..finished(text) }
}

fn listed(logprobs: &Value) -> Vec<&str> {
    let tokens = logprobs["content"].as_array().or(logprobs["tokens"].as_array()).unwrap();
    tokens.iter().map(|t| t["token"].as_str().or(t.as_str()).unwrap()).collect()
}

#[test]
fn logprobs_list_the_tokens_of_the_text_shown() {
    let tokens = ["ab", "cd", "e"].map(|t| spelled(t, -1.0, &[]));
    // A token cut by the end of the text is listed whole.
    assert_eq!(shown(&tokens, 0, std::slice::from_ref(&(0..3))), tokens[..2]);
    assert_eq!(shown(&tokens, 2, &[0..2, 5..6]), [tokens[1].clone()]);
    // A stop string cut the text before the last token.
    let cut = spelled_choice(&["Ma", "drid", "."], "Madrid");
    let choice = TextDialect::new(meta(), false).choice(&cut);
    assert_eq!((listed(&choice["logprobs"]), &choice["logprobs"]["text_offset"]), (vec!["Ma", "drid"], &json!([0, 2])));
    let chat = ChatDialect::new(meta(), ReasoningSplitter::new(false), CallStyle::None, false).choice(&cut);
    assert_eq!(listed(&chat["logprobs"]), ["Ma", "drid"]);
    // The message shows neither the reasoning nor the tags around it.
    let thought = spelled_choice(&["<think>", "hm", "</think>", "\n\n", "Blue", "."], "<think>hm</think>\n\nBlue.");
    let mut d = ChatDialect::new(meta(), ReasoningSplitter::new(true), CallStyle::None, false);
    let choice = d.choice(&thought);
    assert_eq!((&choice["message"]["content"], listed(&choice["logprobs"])), (&json!("Blue."), vec!["Blue", "."]));
    // Nor tool calls; tokens before the generated ones (a prefill) are not spelled.
    let (text, call) = CALL_REPLY.split_at(10);
    let called = Finished { generated_from: 5, ..spelled_choice(&["ing.\n", call], CALL_REPLY) };
    let choice = ChatDialect::new(meta(), ReasoningSplitter::new(false), CallStyle::Tools, false).choice(&called);
    assert_eq!((&choice["message"]["content"], listed(&choice["logprobs"])), (&json!(text.trim_end()), vec!["ing.\n"]));
}

#[test]
fn chat_content_is_found_past_the_tags_and_calls_before_it() {
    let chat = |splitter, calls| ChatDialect::new(meta(), splitter, calls, false);
    let content = |choice: &Value| {
        let tokens = choice["logprobs"]["content"].as_array().unwrap();
        tokens.iter().map(|t| (t["token"].as_str().unwrap().to_string(), t["logprob"].as_f64().unwrap())).collect::<Vec<_>>()
    };
    // Text after a call that its arguments hold too.
    let (head, tail) = ("\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"", "\"}}\n</tool_call>\n");
    let called = spelled_choice(&["Checking.", head, "Paris", tail, "Paris"], &format!("Checking.{head}Paris{tail}Paris"));
    let choice = chat(ReasoningSplitter::new(false), CallStyle::Tools).choice(&called);
    assert_eq!(choice["message"]["content"], "Checking.Paris");
    assert_eq!(content(&choice), [("Checking.".to_string(), 0.0), ("Paris".to_string(), -4.0)]);
    // Text right after the reasoning that its closing tag spells too, also
    // after an empty reasoning block that the prompt opened.
    let thought = spelled_choice(&["<think>", "hm", "</think>", "\n\n", "in"], "<think>hm</think>\n\nin");
    assert_eq!(content(&chat(ReasoningSplitter::new(true), CallStyle::None).choice(&thought)), [("in".to_string(), -4.0)]);
    let opened = spelled_choice(&["</think>", "\n\n", "in"], "</think>\n\nin");
    assert_eq!(content(&chat(ReasoningSplitter::opened(), CallStyle::None).choice(&opened)), [("in".to_string(), -2.0)]);
}

#[test]
fn tokens_lie_where_their_bytes_decode() {
    let spans = |pieces: &[&[u8]]| {
        let mut spans = TokenSpans::new(0);
        spans.extend(&pieces.iter().map(|bytes| token_of(bytes, 0.0)).collect::<Vec<_>>());
        spans.spans().to_vec()
    };
    // An invalid byte decodes to a U+FFFD of three bytes.
    assert_eq!(spans(&[b"x", &[0xE6], b"y", b"z"]), [0..1, 1..4, 4..5, 5..6]);
    // A character split between tokens is part of each, as is one U+FFFD of an invalid sequence.
    assert_eq!(spans(&[&[0xF0, 0x9F, 0x98], &[0x8A], b" ok"]), [0..4, 0..4, 4..7]);
    assert_eq!(spans(&[&[0xE6], &[0x97], b"y"]), [0..3, 0..3, 3..4]);
    // No bytes, or the start of a character still incomplete, take no room.
    assert_eq!(spans(&[b"a", b"", b"b", &[0xF0, 0x9F]]), [0..1, 1..1, 1..2, 2..2]);
}

#[test]
fn logprobs_follow_the_decoded_text() {
    // A stop string cut the text after bytes that decoded to a U+FFFD.
    let tokens = vec![token_of(b"x", -1.0), token_of(&[0xE6], -2.0), token_of(b"y", -3.0), token_of(b"z", -4.0)];
    let cut = Finished { logprobs: Some(tokens), ..finished("x\u{FFFD}y") };
    let logprobs = &TextDialect::new(meta(), false).choice(&cut)["logprobs"];
    assert_eq!((&logprobs["token_logprobs"], &logprobs["text_offset"]), (&json!([-1.0, -2.0, -3.0]), &json!([0, 1, 2])));
    // Offsets count the characters of the text, not those of each token's own spelling.
    let tokens = vec![token_of(&[0xF0, 0x9F, 0x98], -1.0), token_of(&[0x8A], -2.0), token_of(b" ok", -3.0)];
    let emoji = Finished { logprobs: Some(tokens), ..finished("\u{1F60A} ok") };
    assert_eq!(TextDialect::new(meta(), false).choice(&emoji)["logprobs"]["text_offset"], json!([0, 0, 1]));
    // A chat message's content starts where its first token decodes to, past a U+FFFD.
    let tokens = vec![token_of(&[0xE6], -1.0), token_of(b"</think>", -2.0), token_of(b"B", -3.0), token_of(b"lue", -4.0)];
    let thought = Finished { logprobs: Some(tokens), ..finished("\u{FFFD}</think>Blue") };
    let choice = ChatDialect::new(meta(), ReasoningSplitter::opened(), CallStyle::None, false).choice(&thought);
    assert_eq!((&choice["message"]["content"], listed(&choice["logprobs"])), (&json!("Blue"), vec!["B", "lue"]));
}

#[test]
fn token_spans_cover_any_bytes_in_order() {
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(7);
    // Bytes that make characters of every length, split or not, and invalid sequences.
    let alphabet = [b'a', b' ', 0xC3, 0xA9, 0xE6, 0x97, 0xA5, 0xF0, 0x9F, 0x98, 0x8A, 0xFF, 0x80];
    for _ in 0..2000 {
        let mut tokens: Vec<SpelledToken> = (0..rng.gen_range(1..8))
            .map(|_| token_of(&(0..rng.gen_range(0..4)).map(|_| alphabet[rng.gen_range(0..alphabet.len())]).collect::<Vec<_>>(), 0.0))
            .collect();
        // A last token that ends any character still open.
        tokens.push(token_of(b"a", 0.0));
        let mut spans = TokenSpans::new(0);
        spans.extend(&tokens);
        let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.bytes.clone()).collect();
        let text = String::from_utf8_lossy(&bytes);
        let spans = spans.spans();
        assert_eq!(spans.len(), tokens.len());
        // Spans start in order, and those of the tokens with text leave no gap in it.
        let mut reach = 0;
        for (i, span) in spans.iter().enumerate() {
            assert!(span.start <= span.end && text.is_char_boundary(span.start) && text.is_char_boundary(span.end), "{tokens:?}");
            assert!(i == 0 || spans[i - 1].start <= span.start, "{tokens:?}");
            if !span.is_empty() {
                assert!(span.start <= reach && reach <= span.end, "{tokens:?}");
                reach = span.end;
            }
        }
        assert_eq!(reach, text.len(), "{tokens:?}");
    }
}

/// The chunks of `done` streamed by `dialect` as the server streams it: the
/// start of the reply given before generation, then the generated text in
/// pieces of `size` bytes or more (never splitting a character), each with
/// the tokens so far that spell it, then the last chunks.
fn stream(dialect: &mut dyn Dialect, done: &Finished, size: usize) -> Vec<Value> {
    let (tokens, from) = (done.logprobs.as_deref(), done.generated_from);
    let mut chunks = if from > 0 { dialect.delta(&done.text[..from], None) } else { Vec::new() };
    let mut at = from;
    while at < done.text.len() {
        let end = ((at + size).min(done.text.len())..=done.text.len()).find(|&end| done.text.is_char_boundary(end)).unwrap();
        let spelled = |n: &usize| tokens.unwrap()[..*n].iter().map(|t| t.bytes.len()).sum::<usize>() >= end - from;
        let given = tokens.map(|t| &t[..(0..=t.len()).find(spelled).unwrap_or(t.len())]);
        chunks.extend(dialect.delta(&done.text[at..end], given));
        at = end;
    }
    chunks.extend(dialect.finish(done));
    chunks
}

/// The log-probabilities of a choice streamed in `chunks`, all together.
fn streamed_logprobs(chunks: &[Value]) -> Value {
    let logprobs: Vec<&Value> = chunks.iter().map(|c| &c["choices"][0]["logprobs"]).filter(|l| !l.is_null()).collect();
    if logprobs.iter().any(|l| l.get("content").is_some()) {
        return json!({ "content": logprobs.iter().flat_map(|l| l["content"].as_array().unwrap().clone()).collect::<Vec<_>>() });
    }
    let field = |name: &str| logprobs.iter().flat_map(|l| l[name].as_array().unwrap().clone()).collect::<Vec<_>>();
    json!({ "tokens": field("tokens"), "token_logprobs": field("token_logprobs"), "top_logprobs": field("top_logprobs"), "text_offset": field("text_offset") })
}

#[test]
fn streamed_chunks_carry_the_logprobs_of_their_own_text() {
    let (head, tail) = ("\n<tool_call>\n{\"name\": \"f\", \"arguments\": {\"city\": \"", "\"}}\n</tool_call>\n");
    let replies = [
        (ReasoningSplitter::new(false), CallStyle::None, spelled_choice(&["Ma", "drid", "."], "Madrid")),
        (
            ReasoningSplitter::new(true),
            CallStyle::None,
            spelled_choice(&["<think>", "hm", "</think>", "\n\n", "Blue", "."], "<think>hm</think>\n\nBlue."),
        ),
        (ReasoningSplitter::opened(), CallStyle::None, spelled_choice(&["</think>", "\n\n", "in"], "</think>\n\nin")),
        (
            ReasoningSplitter::new(false),
            CallStyle::Tools,
            spelled_choice(&["Hi.", head, "Paris", tail, "Paris"], &format!("Hi.{head}Paris{tail}Paris")),
        ),
        (
            ReasoningSplitter::new(false),
            CallStyle::Tools,
            Finished { generated_from: 5, ..spelled_choice(&["ing.\n", &CALL_REPLY[10..]], CALL_REPLY) },
        ),
    ];
    for (splitter, calls, done) in replies {
        let whole = ChatDialect::new(meta(), splitter.clone(), calls, false).choice(&done)["logprobs"].clone();
        let text = TextDialect::new(meta(), false).choice(&done)["logprobs"].clone();
        for size in [1, 3, 7, 1000] {
            let chunks = stream(&mut ChatDialect::new(meta(), splitter.clone(), calls, false), &done, size);
            assert_eq!(streamed_logprobs(&chunks), whole, "{:?} in pieces of {size}", done.text);
            // The chunk that finishes has no text, nor log-probabilities.
            assert_eq!(chunks.last().unwrap()["choices"][0]["logprobs"], Value::Null);
            let chunks = stream(&mut TextDialect::new(meta(), false), &done, size);
            assert_eq!(streamed_logprobs(&chunks), text, "{:?} in pieces of {size}", done.text);
            assert_eq!(chunks.last().unwrap()["choices"][0]["logprobs"], Value::Null);
        }
    }
    // A token comes with the first chunk that shows part of its text.
    let cut = spelled_choice(&["Ma", "drid", "."], "Madrid");
    let chunks = stream(&mut TextDialect::new(meta(), false), &cut, 1);
    let tokens: Vec<&Value> = chunks.iter().map(|c| &c["choices"][0]["logprobs"]["tokens"]).collect();
    assert_eq!(tokens, [&json!(["Ma"]), &json!([]), &json!(["drid"]), &json!([]), &json!([]), &json!([]), &Value::Null]);
    let chunks = stream(&mut ChatDialect::new(meta(), ReasoningSplitter::new(false), CallStyle::None, false), &cut, 3);
    let tokens: Vec<Vec<&str>> = chunks.iter().map(|c| &c["choices"][0]["logprobs"]).filter(|l| !l.is_null()).map(listed).collect();
    assert_eq!(tokens, [vec!["Ma", "drid"], vec![]]);
    // Offsets count the characters of the text streamed before.
    let tokens = vec![token_of(&[0xF0, 0x9F, 0x98], -1.0), token_of(&[0x8A], -2.0), token_of(b" ok", -3.0)];
    let emoji = Finished { logprobs: Some(tokens), ..finished("\u{1F60A} ok") };
    let chunks = stream(&mut TextDialect::new(meta(), false), &emoji, 1);
    let offsets: Vec<&Value> = chunks.iter().map(|c| &c["choices"][0]["logprobs"]["text_offset"]).collect();
    assert_eq!(offsets, [&json!([0, 0]), &json!([1]), &json!([]), &json!([]), &Value::Null]);
}

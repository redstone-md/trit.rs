//! Several choices per request and the log-probabilities of their tokens.

use serde_json::{json, Value};

use super::super::logprobs::shown_tokens;
use super::*;

fn spelled(text: &str, logprob: f32, top: &[(&str, f32)]) -> SpelledToken {
    let top = top.iter().map(|&(t, l)| spelled(t, l, &[])).collect();
    SpelledToken { text: text.into(), bytes: text.as_bytes().to_vec(), logprob, top }
}

#[test]
fn logprobs_take_the_openai_shapes() {
    let tokens = [spelled("Hé", -0.5, &[("Hé", -0.5), ("Ho", -1.5)]), spelled("!", -0.25, &[("!", -0.25), (".", -2.0)])];
    assert_eq!(chat_logprobs(None), Value::Null);
    assert_eq!(
        chat_logprobs(Some(&tokens))["content"][0],
        json!({
            "token": "Hé", "logprob": -0.5, "bytes": [72, 195, 169],
            "top_logprobs": [{ "token": "Hé", "logprob": -0.5, "bytes": [72, 195, 169] }, { "token": "Ho", "logprob": -1.5, "bytes": [72, 111] }],
        })
    );
    assert_eq!(
        text_logprobs(Some(&tokens)),
        json!({
            "tokens": ["Hé", "!"], "token_logprobs": [-0.5, -0.25],
            "top_logprobs": [{ "Hé": -0.5, "Ho": -1.5 }, { "!": -0.25, ".": -2.0 }], "text_offset": [0, 2],
        })
    );
    // Alternatives spelled alike (pieces of characters) keep the most likely one's log-probability.
    let pieces = [spelled("\u{FFFD}", -0.25, &[("\u{FFFD}", -0.25), ("b", -0.5), ("\u{FFFD}", -3.0)])];
    assert_eq!(text_logprobs(Some(&pieces))["top_logprobs"], json!([{ "\u{FFFD}": -0.25, "b": -0.5 }]));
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
    // Streamed, each choice's last chunk carries its index and log-probabilities.
    let last = dialects[1].finish(&done[1]);
    assert_eq!((&last[0]["choices"][0]["index"], &last[0]["choices"][0]["logprobs"]["content"][0]["logprob"]), (&json!(1), &json!(-1.0)));
    let text = TextDialect::new(meta(), true).with_index(1).tail(&done[1]);
    assert_eq!((&text[0]["choices"][0]["index"], &text[0]["choices"][0]["logprobs"]["tokens"]), (&json!(1), &json!(["b"])));
    assert_eq!(text[1]["usage"]["total_tokens"], 13);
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
    assert_eq!(shown_tokens(&tokens, 0, std::slice::from_ref(&(0..3))), tokens[..2]);
    assert_eq!(shown_tokens(&tokens, 2, &[0..2, 5..6]), [tokens[1].clone()]);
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
    assert_eq!(d.finish(&thought).last().unwrap()["choices"][0]["logprobs"], choice["logprobs"], "streamed alike");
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

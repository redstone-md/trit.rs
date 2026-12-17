//! `trit serve` with several choices per request (`n`), sampled from one
//! processing of the prompt, and with log-probabilities of the tokens.

mod common;

use std::io::Write;
use std::net::Shutdown;

use serde_json::{json, Value};

use common::server::{
    connect, post, read_reply, serve, serve_configured, serve_with, start, stream_chunks, tokenizer, Guesses, PanicsOnce, ALPHABET,
    CONTEXT, KEY,
};
use trit::inference::server::ServerConfig;
use trit::inference::{derive_seed, ChatTemplate};

fn chat(n: usize, seed: u64, stream: bool) -> Value {
    json!({
        "messages": [{ "role": "user", "content": "Tell me a story." }],
        "n": n, "seed": seed, "temperature": 1.1, "top_k": 0, "max_tokens": 7,
        "logprobs": true, "top_logprobs": 2, "stream": stream, "stream_options": { "include_usage": true },
    })
}

#[test]
fn chat_choices_are_the_samples_of_their_seeds() {
    let addr = start();
    let body = post(addr, "/v1/chat/completions", &chat(3, 7, false)).json();
    let choices = body["choices"].as_array().unwrap();
    assert_eq!(choices.len(), 3);
    let mut completion_tokens = 0;
    for (i, choice) in choices.iter().enumerate() {
        assert_eq!(choice["index"], i);
        // Choice `i` is what a single request seeded with `derive_seed(7, i)` gets.
        let alone = post(addr, "/v1/chat/completions", &chat(1, derive_seed(7, i), false)).json();
        assert_eq!(choice["message"], alone["choices"][0]["message"], "choice {i}");
        assert_eq!(choice["logprobs"], alone["choices"][0]["logprobs"], "choice {i}");
        let content = choice["logprobs"]["content"].as_array().unwrap();
        let text: String = content.iter().map(|t| t["token"].as_str().unwrap()).collect();
        assert_eq!(text, choice["message"]["content"].as_str().unwrap());
        for token in content {
            let top = token["top_logprobs"].as_array().unwrap();
            assert_eq!(top.len(), 2);
            assert!(token["logprob"].as_f64().unwrap() <= 0.0 && top[0]["logprob"].as_f64() >= top[1]["logprob"].as_f64());
        }
        completion_tokens += alone["usage"]["completion_tokens"].as_u64().unwrap();
    }
    assert_eq!(body["usage"]["completion_tokens"], completion_tokens);
    assert_eq!(body["usage"]["prompt_tokens"], post(addr, "/v1/chat/completions", &chat(1, 0, false)).json()["usage"]["prompt_tokens"]);
    let distinct: std::collections::HashSet<String> = choices.iter().map(|c| c["message"]["content"].to_string()).collect();
    assert!(distinct.len() > 1, "the choices are different samples");
}

#[test]
fn streamed_choices_interleave_by_index() {
    let addr = start();
    let whole = post(addr, "/v1/chat/completions", &chat(2, 3, false)).json();
    let chunks = stream_chunks(&post(addr, "/v1/chat/completions", &chat(2, 3, true)));
    let (usage, chunks) = chunks.split_last().unwrap();
    // The second request found the prompt cached by the first.
    for key in ["prompt_tokens", "completion_tokens", "total_tokens"] {
        assert_eq!(usage["usage"][key], whole["usage"][key], "{key}");
    }
    assert_eq!(usage["usage"]["prompt_tokens_details"]["cached_tokens"], whole["usage"]["prompt_tokens"].as_u64().unwrap() - 1);
    for i in 0..2 {
        let own: Vec<&Value> = chunks.iter().map(|c| &c["choices"][0]).filter(|c| c["index"] == i).collect();
        assert_eq!(own[0]["delta"]["role"], "assistant");
        let text: String = own.iter().filter_map(|c| c["delta"]["content"].as_str()).collect();
        let want = &whole["choices"][i];
        assert_eq!(text, want["message"]["content"].as_str().unwrap(), "choice {i}");
        // Each chunk carries the log-probabilities of its own text; the last, none.
        let (last, own) = own.split_last().unwrap();
        assert_eq!((&last["finish_reason"], &last["logprobs"]), (&want["finish_reason"], &Value::Null), "choice {i}");
        let content: Vec<&Value> =
            own.iter().filter(|c| !c["logprobs"].is_null()).flat_map(|c| c["logprobs"]["content"].as_array().unwrap()).collect();
        assert_eq!(json!(content), want["logprobs"]["content"], "choice {i}");
        assert!(own.iter().all(|c| c["delta"]["content"].as_str().is_none_or(str::is_empty) || !c["logprobs"].is_null()), "choice {i}");
    }
}

#[test]
fn streamed_text_choices_carry_the_logprobs_of_their_chunks() {
    let addr = start();
    let request = json!({ "prompt": "Once upon", "n": 2, "seed": 4, "temperature": 1.0, "logprobs": 2, "max_tokens": 9, "stream": true });
    let chunks = stream_chunks(&post(addr, "/v1/completions", &request));
    let mut whole = request.clone();
    whole["stream"] = json!(false);
    let whole = post(addr, "/v1/completions", &whole).json();
    for i in 0..2 {
        let own: Vec<&Value> = chunks.iter().map(|c| &c["choices"][0]).filter(|c| c["index"] == i).collect();
        let (last, own) = own.split_last().unwrap();
        assert_eq!(last["logprobs"], Value::Null);
        // Only the empty chunk before the generated text has none.
        let generated: Vec<&Value> = own.iter().map(|c| &c["logprobs"]).filter(|l| !l.is_null()).collect();
        assert!(generated.len() + 1 >= own.len() && generated.len() > 1, "{own:?}");
        let field = |name: &str| json!(generated.iter().flat_map(|l| l[name].as_array().unwrap()).collect::<Vec<_>>());
        let want = &whole["choices"][i]["logprobs"];
        for name in ["tokens", "token_logprobs", "top_logprobs", "text_offset"] {
            assert_eq!(field(name), want[name], "choice {i}: {name}");
        }
    }
}

#[test]
fn text_completions_take_choices_and_logprob_counts() {
    let addr = start();
    let request = json!({ "prompt": "Once upon", "n": 2, "seed": 5, "temperature": 1.0, "logprobs": 1, "max_tokens": 4 });
    let body = post(addr, "/v1/completions", &request).json();
    let choices = body["choices"].as_array().unwrap();
    assert_eq!((choices.len(), &choices[1]["index"]), (2, &json!(1)));
    for choice in choices {
        let logprobs = &choice["logprobs"];
        let tokens: String = logprobs["tokens"].as_array().unwrap().iter().map(|t| t.as_str().unwrap()).collect();
        assert_eq!(tokens, choice["text"].as_str().unwrap());
        assert_eq!(logprobs["text_offset"][0], 0);
        assert!(logprobs["top_logprobs"].as_array().unwrap().iter().all(|t| t.as_object().unwrap().len() == 1));
    }
    assert_eq!(body["usage"]["completion_tokens"], 8);
    // Without `logprobs` the field stays null.
    let plain = post(addr, "/v1/completions", &json!({ "prompt": "Once upon", "max_tokens": 2 })).json();
    assert_eq!(plain["choices"][0]["logprobs"], Value::Null);
    let llama = post(addr, "/completion", &json!({ "prompt": "Once upon", "n": 2 }));
    assert_eq!(llama.status, 400);
    // llama.cpp's endpoint reports no log-probabilities and ignores the field, as it always did.
    for logprobs in [json!(true), json!(50)] {
        let llama = post(addr, "/completion", &json!({ "prompt": "Once upon", "logprobs": logprobs }));
        assert_eq!(llama.status, 200, "{}", llama.body);
        assert!(llama.json().get("logprobs").is_none(), "{}", llama.body);
    }
    // No choice, too many, the flag of chat completions, or the prompt
    // echoed (whose log-probabilities are not reported) are invalid requests.
    for (key, bad) in [("n", json!(0)), ("n", json!(65)), ("logprobs", json!(true)), ("echo", json!(true))] {
        let reply = post(addr, "/v1/completions", &json!({ "prompt": "Once upon", key: bad }));
        let kind = reply.json()["error"]["type"].as_str().map(String::from);
        assert_eq!((reply.status, kind.as_deref()), (400, Some("invalid_request_error")), "{key}: {bad} gave {}", reply.body);
    }
}

/// The tokens of a choice's log-probabilities, joined.
fn joined(tokens: &[Value], key: Option<&str>) -> String {
    tokens.iter().map(|t| key.map_or(t, |k| &t[k]).as_str().unwrap()).collect()
}

#[test]
fn logprobs_spell_the_text_a_stop_string_cut() {
    let addr = start();
    let stop = json!(["e", "a", "o", " "]);
    let text = json!({ "prompt": "Once upon", "n": 4, "seed": 9, "temperature": 1.0, "logprobs": 0, "max_tokens": 24, "stop": stop });
    let chat = json!({
        "messages": [{ "role": "user", "content": "Tell me a story." }], "n": 4, "seed": 9, "temperature": 1.0,
        "logprobs": true, "max_tokens": 24, "stop": stop,
    });
    let (text, chat) = (post(addr, "/v1/completions", &text).json(), post(addr, "/v1/chat/completions", &chat).json());
    let mut cut = 0;
    for (t, c) in text["choices"].as_array().unwrap().iter().zip(chat["choices"].as_array().unwrap()) {
        assert_eq!(joined(t["logprobs"]["tokens"].as_array().unwrap(), None), t["text"].as_str().unwrap());
        assert_eq!(joined(c["logprobs"]["content"].as_array().unwrap(), Some("token")), c["message"]["content"].as_str().unwrap());
        cut += usize::from(t["finish_reason"] == "stop") + usize::from(c["finish_reason"] == "stop");
    }
    assert!(cut >= 4, "stop strings ended {cut} of 8 choices");
}

#[test]
fn speculative_servers_sample_choices_one_after_another() {
    let template = ChatTemplate::Plain { user: "User: ".into(), assistant: "Assistant:".into() };
    let addr = serve(ALPHABET.into(), template, 128, Guesses::Head);
    let greedy = |n: usize| json!({ "messages": [{ "role": "user", "content": "hi" }], "n": n, "temperature": 0, "max_tokens": 6 });
    let one = post(addr, "/v1/chat/completions", &greedy(1)).json();
    let two = post(addr, "/v1/chat/completions", &greedy(2)).json();
    for choice in two["choices"].as_array().unwrap() {
        assert_eq!(choice["message"], one["choices"][0]["message"]);
    }
    assert_eq!(two["usage"]["completion_tokens"], 2 * one["usage"]["completion_tokens"].as_u64().unwrap());
}

#[test]
fn choices_too_large_for_memory_are_refused_before_any_response() {
    let plain = || ChatTemplate::Plain { user: "User: ".into(), assistant: "Assistant:".into() };
    let tight = |config: ServerConfig| ServerConfig { choices_ram: Some(1), ..config };
    let addr = serve_configured(tokenizer, plain(), CONTEXT, Guesses::None, tight);
    // Streamed or not, the request gets a plain error, not a started response.
    for stream in [false, true] {
        let reply = post(addr, "/v1/chat/completions", &chat(2, 1, stream));
        assert_eq!((reply.status, reply.json()["error"]["type"].as_str()), (400, Some("invalid_request_error")), "{}", reply.body);
        assert!(reply.json()["error"]["message"].as_str().unwrap().contains("'n'"), "{}", reply.body);
    }
    // One choice needs no cache of its own, nor do choices sampled one after another.
    assert_eq!(post(addr, "/v1/chat/completions", &chat(1, 1, true)).status, 200);
    // A bound above the memory available is the bound all the same: the
    // choices generate, with no refusal while they do.
    let roomy = serve_configured(tokenizer, plain(), CONTEXT, Guesses::None, |c| ServerConfig { choices_ram: Some(u64::MAX), ..c });
    for stream in [false, true] {
        let reply = post(roomy, "/v1/chat/completions", &chat(2, 1, stream));
        assert!(reply.status == 200 && !reply.body.contains("\"error\""), "{}", reply.body);
    }
    let one_by_one = serve_configured(tokenizer, plain(), CONTEXT, Guesses::Head, tight);
    let reply = post(one_by_one, "/v1/chat/completions", &chat(2, 1, false));
    assert_eq!((reply.status, reply.json()["choices"].as_array().map(Vec::len)), (200, Some(2)), "{}", reply.body);
}

#[test]
fn half_closed_clients_get_every_choice() {
    let addr = start();
    let request = json!({ "prompt": "Once upon a time", "n": 2, "seed": 3, "temperature": 1.0, "max_tokens": 40 });
    let whole = post(addr, "/v1/completions", &request).json();
    // Seen half-closed while the choices are sampled, the client gets the
    // reply in chunks as soon as that is seen, and every choice in it.
    let body = request.to_string();
    let mut s = connect(addr);
    let head = format!("POST /v1/completions HTTP/1.1\r\nAuthorization: Bearer {KEY}\r\nContent-Length: {}\r\n\r\n", body.len());
    s.write_all(format!("{head}{body}").as_bytes()).unwrap();
    s.shutdown(Shutdown::Write).unwrap();
    let reply = read_reply(s);
    assert!(reply.status == 200 && reply.head.contains("Transfer-Encoding: chunked"), "{}", reply.head);
    let half = reply.json();
    assert_eq!((&half["choices"], &half["usage"]["completion_tokens"]), (&whole["choices"], &whole["usage"]["completion_tokens"]));
}

#[test]
fn a_failure_while_sampling_choices_fails_only_its_request() {
    let plain = ChatTemplate::Plain { user: "User: ".into(), assistant: "Assistant:".into() };
    // The 4th token decoded panics: one of the second step of the choices,
    // which they reach every time, seeded to draw the same tokens.
    let addr = serve_with(|| PanicsOnce::at(4), plain, CONTEXT, Guesses::None);
    let request = json!({ "prompt": "Once upon a time", "n": 3, "seed": 8, "max_tokens": 20 });
    let failed = post(addr, "/v1/completions", &request);
    assert_eq!((failed.status, failed.json()["error"]["type"].as_str()), (500, Some("server_error")), "{}", failed.body);
    // The server goes on.
    let reply = post(addr, "/v1/completions", &request);
    assert_eq!((reply.status, reply.json()["choices"].as_array().map(Vec::len)), (200, Some(3)), "{}", reply.body);
    // Every choice spells two tokens or more (one a character), so the first two steps decode six.
    assert!(reply.json()["choices"].as_array().unwrap().iter().all(|c| c["text"].as_str().unwrap().chars().count() >= 2), "{}", reply.body);
}

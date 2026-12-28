//! `trit serve` over real sockets: a tiny random model behind the
//! OpenAI-compatible server, driven with raw HTTP requests.
//!
//! Tool calls, images and the prompt cache across conversations have their
//! own suites (`server_tools`, `server_vision`, `server_prompt_cache`).

mod common;

use std::io::{Read, Write};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use common::server::{
    chat_request, connect, get, post, read_reply, send, serve_with, start, stream_chunks, tokenizer, Guesses, PanicsOnce, CONTEXT, KEY,
};
use trit::inference::ChatTemplate;
use trit::prelude::*;

#[test]
fn chat_completion_reuses_the_prompt_cache() {
    let addr = start();
    let prompt_tokens = tokenizer().encode("Be brief.\nUser: hi\nAssistant:").len();
    let first = post(addr, "/v1/chat/completions", &chat_request(false));
    assert_eq!(first.status, 200, "{}", first.body);
    assert!(first.head.contains("Content-Type: application/json"));
    let v = first.json();
    assert_eq!((v["object"].as_str(), v["model"].as_str()), (Some("chat.completion"), Some("tiny")));
    assert!(v["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert!(v["created"].as_u64().unwrap() > 0);
    let choice = &v["choices"][0];
    assert_eq!(choice["message"]["role"], "assistant");
    assert!(choice["message"]["content"].is_string());
    assert!(["stop", "length"].contains(&choice["finish_reason"].as_str().unwrap()));
    assert_eq!(v["usage"]["prompt_tokens"], prompt_tokens);
    assert!(v["usage"]["completion_tokens"].as_u64().unwrap() <= 8);
    assert_eq!(v["usage"]["prompt_tokens_details"]["cached_tokens"], 0);

    // The same conversation again: everything but the last prompt token is reused,
    // and greedy decoding gives the same reply.
    let again = post(addr, "/chat/completions", &chat_request(false)).json();
    assert_eq!(again["choices"][0]["message"], choice["message"]);
    assert_eq!(again["usage"]["prompt_tokens_details"]["cached_tokens"], prompt_tokens - 1);
    assert_eq!(again["timings"]["cache_n"], prompt_tokens - 1);
    assert_eq!(again["timings"]["prompt_n"], 1);
    assert_ne!(again["id"], v["id"]);
}

#[test]
fn chat_completion_streams_server_sent_events() {
    let addr = start();
    let reference = post(addr, "/v1/chat/completions", &chat_request(false)).json();
    let reply = post(addr, "/v1/chat/completions", &chat_request(true));
    assert_eq!(reply.status, 200);
    assert!(reply.head.contains("Content-Type: text/event-stream"), "{}", reply.head);
    let chunks = stream_chunks(&reply);
    assert!(chunks.iter().all(|c| c["object"] == "chat.completion.chunk" && c["id"] == chunks[0]["id"]));
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");

    // Content deltas, one finish chunk, then the usage chunk.
    let (usage, body) = chunks.split_last().unwrap();
    let (finish, deltas) = body.split_last().unwrap();
    assert_eq!(usage["choices"], json!([]));
    for key in ["prompt_tokens", "completion_tokens", "total_tokens"] {
        assert_eq!(usage["usage"][key], reference["usage"][key], "{key}");
    }
    assert_eq!(finish["choices"][0]["finish_reason"], reference["choices"][0]["finish_reason"]);
    assert!(deltas.iter().all(|c| c["choices"][0]["finish_reason"].is_null()));
    let text: String = deltas.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect();
    assert_eq!(text, reference["choices"][0]["message"]["content"].as_str().unwrap());
}

#[test]
fn text_completions_stream_and_not() {
    let addr = start();
    let request = |stream: bool| json!({ "prompt": "Once upon", "temperature": 0, "stream": stream });
    let full = post(addr, "/v1/completions", &request(false)).json();
    assert_eq!(full["object"], "text_completion");
    // `max_tokens` defaults to the server's limit.
    assert_eq!(full["usage"]["completion_tokens"], 6);
    assert_eq!(full["choices"][0]["finish_reason"], "length");

    let chunks: Vec<Value> = stream_chunks(&post(addr, "/v1/completions", &request(true)));
    let text: String = chunks.iter().filter_map(|c| c["choices"][0]["text"].as_str()).collect();
    assert_eq!(text, full["choices"][0]["text"].as_str().unwrap());
    assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "length");

    let llama = post(addr, "/completion", &json!({ "prompt": "Once upon", "temperature": 0, "n_predict": 6 })).json();
    assert_eq!(llama["content"], full["choices"][0]["text"]);
    assert_eq!(llama["tokens_predicted"], 6);
    let tokens = post(addr, "/v1/completions", &json!({ "prompt": [2, 3, 4], "max_tokens": 2 })).json();
    assert_eq!(tokens["usage"]["prompt_tokens"], 3);
}

#[test]
fn penalties_and_biases_are_honoured() {
    let addr = start();
    let request = |extra: Value| {
        let mut body = json!({ "prompt": [2, 3, 4], "temperature": 0, "max_tokens": 6, "logprobs": 0 });
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        body
    };
    let text = |extra: Value| {
        let reply = post(addr, "/v1/completions", &request(extra)).json();
        reply["choices"][0]["text"].as_str().unwrap_or_else(|| panic!("no text: {reply}")).to_string()
    };
    // Biased up, one token takes every place; its frequency penalty lets others in; banned, it never comes.
    let forced = text(json!({ "logit_bias": { "5": 50 } }));
    assert_eq!(text(json!({ "logit_bias": { "5": 50 }, "frequency_penalty": 0, "presence_penalty": 0 })), forced);
    let one = forced.chars().next().unwrap();
    assert_eq!(forced, one.to_string().repeat(6));
    assert!(!text(json!({ "logit_bias": { "5": -100 } })).contains(one));
    let mixed = text(json!({ "logit_bias": { "5": 4, "6": 3.5 }, "frequency_penalty": 2 }));
    assert_ne!(mixed, text(json!({ "logit_bias": { "5": 4, "6": 3.5 } })));
}

#[test]
fn bad_penalties_and_unenforced_constraints_are_refused() {
    let addr = start();
    for extra in [
        json!({ "presence_penalty": "bad" }),
        json!({ "frequency_penalty": 3 }),
        json!({ "logit_bias": { "x": 1 } }),
        json!({ "guided_choice": ["a"] }),
        json!({ "response_format": { "type": "json_object" } }),
    ] {
        for path in ["/v1/completions", "/completion"] {
            let mut body = json!({ "prompt": "hi", "max_tokens": 1 });
            body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            let reply = post(addr, path, &body);
            let key = extra.as_object().unwrap().keys().next().unwrap();
            assert_eq!(reply.status, 400, "{path}: {extra}");
            assert!(reply.json()["error"]["message"].as_str().unwrap().contains(&format!("'{key}'")), "{path}: {extra}");
        }
    }
}

#[test]
fn http_protocol_details() {
    let addr = start();
    let models = get(addr, "/v1/models").json();
    assert_eq!(models["object"], "list");
    let card = &models["data"][0];
    assert_eq!((card["id"].as_str(), card["object"].as_str(), card["owned_by"].as_str()), (Some("tiny"), Some("model"), Some("trit")));
    assert!(card["created"].as_u64().unwrap() > 0);
    assert_eq!(get(addr, "/v1/models/tiny").json()["id"], "tiny");

    let preflight = send(
        addr,
        "OPTIONS /v1/chat/completions HTTP/1.1\r\nOrigin: http://x\r\nAccess-Control-Request-Headers: authorization,content-type\r\n\r\n",
    );
    assert_eq!(preflight.status, 204);
    assert!(preflight.head.contains("Access-Control-Allow-Headers: authorization,content-type"));
    assert!(preflight.head.contains("Access-Control-Allow-Origin: *"));

    // The API key is checked everywhere but /health.
    let health = send(addr, "GET /health HTTP/1.1\r\n\r\n");
    assert_eq!((health.status, health.json()["status"].as_str()), (200, Some("ok")));
    let denied = send(addr, "GET /v1/models HTTP/1.1\r\nAuthorization: Bearer wrong\r\n\r\n");
    assert_eq!((denied.status, denied.json()["error"]["type"].as_str()), (401, Some("authentication_error")));

    let missing = get(addr, "/v1/embeddings");
    assert_eq!((missing.status, missing.json()["error"]["type"].as_str()), (404, Some("invalid_request_error")));
    assert_eq!(get(addr, "/v1/chat/completions").status, 405);
    let invalid = post(addr, "/v1/chat/completions", &json!({ "messages": "hi" }));
    assert_eq!(invalid.status, 400);
    assert!(invalid.json()["error"]["message"].as_str().unwrap().contains("messages"));
    let long = "a".repeat(CONTEXT);
    let too_long = post(addr, "/v1/chat/completions", &json!({ "messages": [{ "role": "user", "content": long }] }));
    assert_eq!(too_long.status, 400);
    assert!(too_long.json()["error"]["message"].as_str().unwrap().contains("context"));
    let not_json = send(addr, &format!("POST /v1/completions HTTP/1.1\r\nx-api-key: {KEY}\r\nContent-Length: 3\r\n\r\n{{{{x"));
    assert_eq!(not_json.status, 400);

    // `Expect: 100-continue`: the body is sent only after the interim response.
    let body = json!({ "prompt": "ab", "max_tokens": 1 }).to_string();
    let mut s = connect(addr);
    let head = format!(
        "POST /v1/completions HTTP/1.1\r\nAuthorization: Bearer {KEY}\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    s.write_all(head.as_bytes()).unwrap();
    let mut interim = [0u8; 25];
    s.read_exact(&mut interim).unwrap();
    assert_eq!(&interim, b"HTTP/1.1 100 Continue\r\n\r\n");
    s.write_all(body.as_bytes()).unwrap();
    let reply = read_reply(s);
    assert_eq!((reply.status, reply.json()["usage"]["completion_tokens"].as_u64()), (200, Some(1)));
}

#[test]
fn idle_connections_do_not_hold_up_other_clients() {
    let addr = start();
    // Connections that never send a request (browser preconnects, scans)
    // wait for the 60 s request timeout on their own threads.
    let idle: Vec<_> = (0..3).map(|_| connect(addr)).collect();
    let mut half_sent = connect(addr);
    half_sent.write_all(b"POST /v1/completions HTTP/1.1\r\nContent-Length: 100\r\n\r\n{").unwrap();
    let t0 = Instant::now();
    assert_eq!(get(addr, "/health").json()["status"], "ok");
    let reply = post(addr, "/v1/completions", &json!({ "prompt": "ab", "max_tokens": 2, "temperature": 0 }));
    assert_eq!((reply.status, reply.json()["usage"]["completion_tokens"].as_u64()), (200, Some(2)));
    assert!(t0.elapsed() < Duration::from_secs(20), "took {:?}", t0.elapsed());
    drop((idle, half_sent));
}

#[test]
fn half_closed_clients_get_the_whole_reply() {
    let addr = start();
    let request = json!({ "prompt": "Once upon a time", "max_tokens": 40, "temperature": 0 });
    let whole = post(addr, "/v1/completions", &request).json();
    assert_eq!((whole["usage"]["completion_tokens"].as_u64(), &whole["choices"][0]["finish_reason"]), (Some(40), &json!("length")));
    // `nc -N`, socat and some proxies shut down their sending side after the
    // request and keep reading: that is no disconnect.
    let body = request.to_string();
    let mut s = connect(addr);
    let head = format!("POST /v1/completions HTTP/1.1\r\nAuthorization: Bearer {KEY}\r\nContent-Length: {}\r\n\r\n", body.len());
    s.write_all(format!("{head}{body}").as_bytes()).unwrap();
    s.shutdown(std::net::Shutdown::Write).unwrap();
    let reply = read_reply(s);
    assert_eq!(reply.status, 200);
    let half = reply.json();
    assert_eq!(half["choices"], whole["choices"]);
    assert_eq!(half["usage"]["completion_tokens"], 40);
}

#[test]
fn strangers_get_no_memory_for_their_bodies() {
    let addr = start();
    // The key is checked before the body is read: no `100 Continue`, but a
    // 401 right away, however large the body was going to be.
    let mut s = connect(addr);
    let head = "POST /v1/completions HTTP/1.1\r\nAuthorization: Bearer wrong\r\nExpect: 100-continue\r\nContent-Length: 30000000\r\n\r\n";
    s.write_all(head.as_bytes()).unwrap();
    let denied = read_reply(s);
    assert_eq!((denied.status, denied.json()["error"]["type"].as_str()), (401, Some("authentication_error")));
}

#[test]
fn a_failure_after_a_half_closed_reply_started_only_cuts_it_off() {
    let plain = ChatTemplate::Plain { user: "User: ".into(), assistant: "Assistant:".into() };
    let addr = serve_with(|| PanicsOnce::at(30), plain, CONTEXT, Guesses::None);
    let body = json!({ "prompt": "Once upon a time", "max_tokens": 40, "temperature": 0 }).to_string();
    let mut s = connect(addr);
    let head = format!("POST /v1/completions HTTP/1.1\r\nAuthorization: Bearer {KEY}\r\nContent-Length: {}\r\n\r\n", body.len());
    s.write_all(format!("{head}{body}").as_bytes()).unwrap();
    s.shutdown(std::net::Shutdown::Write).unwrap();
    // The chunked reply had started when generation failed:
    // the connection closes, with no second response inside the first.
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    assert!(raw.starts_with("HTTP/1.1 200 OK\r\n") && raw.contains("Transfer-Encoding: chunked"), "{raw:?}");
    assert_eq!(raw.matches("HTTP/1.1").count(), 1, "{raw:?}");
    assert!(!raw.ends_with("0\r\n\r\n"), "{raw:?}");
    // The server goes on.
    let reply = post(addr, "/v1/completions", &json!({ "prompt": "ab", "max_tokens": 2 }));
    assert_eq!(reply.status, 200, "{}", reply.body);
}

//! `trit serve` refusing requests: errors clients can tell apart, which reach
//! those that are still sending.

mod common;

use std::io::{Read, Write};
use std::net::SocketAddr;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use common::server::{connect, post, read_reply, serve_configured, start, Guesses, Reply, ALPHABET, JSON_CHARS, KEY};
use trit::inference::{ChatTemplate, Thinking};
use trit::prelude::*;

#[test]
fn prompts_too_long_have_a_code_of_their_own() {
    let template = ChatTemplate::ChatMl { think: Thinking::Unsupported };
    let alphabet = format!("{ALPHABET}{JSON_CHARS}");
    let context = 1024;
    let addr = serve_configured(move || CharTokenizer::from_text(&alphabet), template, context, Guesses::None, |c| c);
    let ask = |len: usize| {
        let body = json!({ "messages": [{ "role": "user", "content": "a".repeat(len) }], "response_format": { "type": "json_object" } });
        let reply = post(addr, "/v1/chat/completions", &body);
        assert_eq!(reply.status, 400, "{}", reply.body);
        reply.json()["error"].clone()
    };
    let check = |e: &Value, tokens: u64| {
        assert_eq!((&e["code"], &e["type"]), (&json!("context_length_exceeded"), &json!("invalid_request_error")));
        assert_eq!((e["n_prompt_tokens"].as_u64(), e["n_ctx"].as_u64()), (Some(tokens), Some(context as u64)));
        let message = e["message"].as_str().unwrap();
        assert!(message.starts_with(&format!("prompt is too long: {tokens} tokens")), "{message}");
        assert!(message.contains(&format!("maximum context length is {context} tokens")), "{message}");
    };
    let over = ask(context);
    let tokens = over["n_prompt_tokens"].as_u64().unwrap();
    check(&over, tokens);
    // One token less than the context, but no room for the reply asked for.
    let tight = ask(context - (tokens as usize - (context - 1)));
    check(&tight, context as u64 - 1);
    assert!(tight["message"].as_str().unwrap().contains("leaves room for 1, and the reply must be"), "{tight}");

    let other = post(addr, "/v1/chat/completions", &json!({ "messages": "hi" })).json();
    assert!(other["error"]["code"].is_null() && other["error"].get("n_ctx").is_none(), "{other}");
}

/// Send `head`, then `body` bytes, and read the reply.
fn refused(addr: SocketAddr, head: &str, body: usize) -> Reply {
    let mut s = connect(addr);
    s.write_all(head.as_bytes()).unwrap();
    s.write_all(&vec![b' '; body]).unwrap();
    read_reply(s)
}

#[test]
fn refusals_reach_clients_that_are_still_sending() {
    let addr = start();
    let head = |key: &str, length: usize, more: &str| {
        format!("POST /v1/completions HTTP/1.1\r\nAuthorization: Bearer {key}\r\nContent-Length: {length}\r\n{more}\r\n")
    };
    // A client may ask for `100 Continue` and not wait for it.
    let expect = "Expect: 100-continue\r\n";
    for more in ["", expect].repeat(20) {
        let denied = refused(addr, &head("wrong", 5 << 20, more), 5 << 20);
        assert_eq!((denied.status, &denied.json()["error"]["code"]), (401, &json!("invalid_api_key")));
    }
    // One that waits gets the refusal instead.
    assert_eq!(refused(addr, &head("wrong", 5 << 20, expect), 0).status, 401);
    let large = refused(addr, &head(KEY, 40 << 20, ""), 40 << 20);
    assert_eq!((large.status, &large.json()["error"]["code"]), (413, &Value::Null));
}

#[test]
fn refused_clients_that_never_finish_are_dropped() {
    let addr = start();
    let mut s = connect(addr);
    s.write_all(b"POST /v1/completions HTTP/1.1\r\nContent-Length: 1000000\r\n\r\n{").unwrap();
    let mut answer = String::new();
    // The whole answer is there at once.
    s.read_to_string(&mut answer).unwrap();
    assert!(answer.starts_with("HTTP/1.1 401"), "{answer}");
    // Then the connection is closed, which a client still sending sees.
    let t0 = Instant::now();
    while s.write_all(b" ").is_ok() {
        assert!(t0.elapsed() < Duration::from_secs(30), "the connection is still open");
        std::thread::sleep(Duration::from_millis(100));
    }
}

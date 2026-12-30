//! `trit serve` and clients that do not just wait for their reply: gone while
//! their prompt is processed or before their turn came, reading with their
//! sending side closed, or waiting long.

mod common;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpStream};
use std::time::Duration;

use serde_json::{json, Value};

use common::server::{
    connect, post, read_reply, serve_configured, start, stream_chunks, tokenizer, Guesses, Reply, ALPHABET, CONTEXT, KEY,
};
use trit::inference::server::ServerConfig;
use trit::inference::{ChatTemplate, PromptCacheConfig};

/// Room for prompts of many forward passes.
const LONG: usize = 5120;

fn start_talkative(context: usize) -> SocketAddr {
    start_with_slots(context, PromptCacheConfig::DEFAULT_SLOTS)
}

/// A server that tells its clients at every occasion that it is still there,
/// keeping `slots` contexts besides the live one.
fn start_with_slots(context: usize, slots: usize) -> SocketAddr {
    let plain = ChatTemplate::Plain { user: "User: ".into(), assistant: "Assistant:".into() };
    let talkative = move |c: ServerConfig| {
        let cache = PromptCacheConfig { slots, ram_bytes: 1 << 30, disk: None };
        ServerConfig { heartbeat: Duration::ZERO, reply_start: Duration::ZERO, cache, ..c }
    };
    serve_configured(tokenizer, plain, context, Guesses::None, talkative)
}

/// A prompt of `len` tokens (one per character) starting with `first`.
fn prompt(first: char, len: usize) -> String {
    std::iter::once(first).chain(ALPHABET.chars().cycle()).take(len).collect()
}

fn request(prompt: &str, stream: bool) -> Value {
    json!({ "prompt": prompt, "max_tokens": 20, "temperature": 0, "stream": stream })
}

/// Send a completion request without waiting for its reply.
fn send_only(addr: SocketAddr, body: &Value) -> TcpStream {
    send_as(addr, "HTTP/1.1", body)
}

fn send_as(addr: SocketAddr, version: &str, body: &Value) -> TcpStream {
    let (mut s, body) = (connect(addr), body.to_string());
    let head = format!("POST /v1/completions {version}\r\nAuthorization: Bearer {KEY}\r\nContent-Length: {}\r\n\r\n", body.len());
    s.write_all(format!("{head}{body}").as_bytes()).unwrap();
    s
}

/// Read from `s` up to and including the first sign of life while the prompt is processed.
fn wait_for_life(s: &TcpStream, stream: bool) {
    let sign = if stream { ": prefill" } else { " \r\n" };
    let mut lines = BufReader::new(s);
    let mut line = String::new();
    while !line.starts_with(sign) {
        line.clear();
        assert!(lines.read_line(&mut line).unwrap() > 0, "the connection was closed");
    }
}

/// Tokens of `text` a one-token completion of it finds cached.
fn cached(addr: SocketAddr, text: &str) -> usize {
    let v = post(addr, "/v1/completions", &json!({ "prompt": text, "max_tokens": 1, "temperature": 0 })).json();
    assert_eq!(v["usage"]["prompt_tokens"], text.len(), "{v}");
    v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() as usize
}

#[test]
fn a_prompt_is_processed_only_while_its_client_is_there() {
    let addr = start_talkative(LONG);
    let live = prompt('L', 200);
    for (stream, first) in [(true, 's'), (false, 'w')] {
        cached(addr, &live);
        let long = prompt(first, LONG - 100);
        let s = send_only(addr, &request(&long, stream));
        wait_for_life(&s, stream);
        drop(s);
        // Sent again, it goes on from the passes run until the client was gone.
        let fed = cached(addr, &long);
        assert!(fed >= 256 && fed < long.len() - 1 && fed.is_multiple_of(256), "stream {stream}: {fed} tokens were fed");

        // Cancelled and not sent again: the conversation before it is still
        // there, and nothing of the cancelled one.
        let other = prompt(first.to_ascii_uppercase(), LONG - 100);
        let s = send_only(addr, &request(&other, stream));
        wait_for_life(&s, stream);
        drop(s);
        assert_eq!(cached(addr, &live), live.len() - 1, "stream {stream}");
        assert_eq!(cached(addr, &other[..1000]), 0, "stream {stream}");
    }
}

#[test]
fn requests_whose_clients_left_the_queue_are_dropped() {
    // Without room for saved contexts, one resumed for them would cost the live one.
    let addr = start_with_slots(LONG, 0);
    let running = prompt('b', LONG - 100);
    let mut busy = send_only(addr, &request(&running, true));
    wait_for_life(&busy, true);
    let dead: Vec<String> = ['p', 'q', 'r', 's'].iter().map(|&c| prompt(c, 2000)).collect();
    for (i, text) in dead.iter().enumerate() {
        drop(send_only(addr, &request(text, i % 2 == 0)));
    }
    let mut rest = String::new();
    busy.read_to_string(&mut rest).unwrap();
    assert!(rest.contains("data: [DONE]"));
    assert_eq!(cached(addr, &running), running.len() - 1);
    let next = post(addr, "/v1/completions", &request("Once upon a time", false));
    assert_eq!((next.status, next.json()["usage"]["completion_tokens"].as_u64()), (200, Some(20)));
    for text in &dead {
        assert_eq!(cached(addr, text), 0);
    }
}

#[test]
fn half_closed_clients_wait_for_long_prompts_too() {
    let body = |stream| request(&prompt('h', 3000), stream);
    let reference = post(start_talkative(LONG), "/v1/completions", &body(false)).json();
    let addr = start_talkative(LONG);
    let half_closed = |stream| {
        let s = send_only(addr, &body(stream));
        s.shutdown(Shutdown::Write).unwrap();
        read_reply(s)
    };
    let whole = half_closed(false).json();
    assert_eq!((&whole["choices"], &whole["usage"]["completion_tokens"]), (&reference["choices"], &json!(20)));
    assert_eq!(text_of(&half_closed(true)), reference["choices"][0]["text"].as_str().unwrap());
}

#[test]
fn clients_of_http_1_0_get_replies_without_chunks() {
    // The replies are started before they are known: to a half-closed client
    // at once, to others because the server is talkative.
    let addr = start_talkative(1200);
    for (stream, half_closed) in [(false, false), (false, true), (true, true)] {
        let s = send_as(addr, "HTTP/1.0", &request(&prompt('o', 1000), stream));
        if half_closed {
            s.shutdown(Shutdown::Write).unwrap();
        }
        let reply = read_reply(s);
        assert!(!reply.head.contains("Transfer-Encoding") && !reply.head.contains("Content-Length"), "{reply:?}");
        match stream {
            true => assert!(reply.body.starts_with(": ") && !text_of(&reply).is_empty(), "{reply:?}"),
            false => assert_eq!((reply.body.starts_with("  "), &reply.json()["usage"]["completion_tokens"]), (true, &json!(20))),
        }
    }
}

/// The text of a streamed completion.
fn text_of(reply: &Reply) -> String {
    stream_chunks(reply).iter().filter_map(|c| c["choices"][0]["text"].as_str()).collect()
}

#[test]
fn waiting_clients_hear_how_far_their_prompt_is() {
    let (quiet, talkative) = (start(), start_talkative(1200));
    let text = prompt('x', 1000);
    // A comment after every pass, the last one of all but the token whose logits are needed.
    let reply = post(talkative, "/v1/completions", &request(&text, true));
    let comments: Vec<&str> = reply.body.split("\n\n").filter(|e| e.starts_with(": prefill")).collect();
    assert_eq!(comments, [": prefill 256/1000", ": prefill 512/1000", ": prefill 768/1000", ": prefill 999/1000"]);
    // The events are those of a stream without comments.
    let short = request("Once upon", true);
    let (plain, noted) = (post(quiet, "/v1/completions", &short), post(talkative, "/v1/completions", &short));
    assert!(noted.body.contains(": generating\n\n") && !plain.body.contains("\n:") && !plain.body.starts_with(':'), "{}", noted.body);
    let choices = |r: &Reply| stream_chunks(r).iter().map(|c| c["choices"].clone()).collect::<Vec<_>>();
    assert_eq!(choices(&plain).len(), choices(&noted).len());
    assert_eq!(choices(&plain)[..2], choices(&noted)[..2]);

    // A JSON reply is started before it is known, with white space.
    let reply = post(talkative, "/v1/completions", &request(&prompt('y', 1000), false));
    assert!(reply.head.contains("Transfer-Encoding: chunked") && reply.body.starts_with("    ") && reply.body.ends_with('}'), "{reply:?}");
    assert_eq!(reply.json()["usage"]["completion_tokens"], 20);
}

#[test]
fn failures_of_started_replies_are_reported_inside_them() {
    let plain = ChatTemplate::Plain { user: "User: ".into(), assistant: "Assistant:".into() };
    let addr = serve_configured(tokenizer, plain, CONTEXT, Guesses::None, |c| ServerConfig { choices_ram: Some(1), ..c });
    for stream in [false, true] {
        let mut body = request("ab", stream);
        body["n"] = json!(2);
        assert_eq!(post(addr, "/v1/completions", &body).status, 400);
        // A reply is started early for a client seen to be half-closed; one
        // refused before its closing arrived gets the plain 400 too.
        let half_closed = || {
            let s = send_only(addr, &body);
            s.shutdown(Shutdown::Write).unwrap();
            read_reply(s)
        };
        let mut replies = std::iter::repeat_with(half_closed).take(100).inspect(|r| assert!([200, 400].contains(&r.status), "{r:?}"));
        let reply = replies.find(|r| r.status == 200).expect("a reply started before it failed");
        let error = if stream { stream_chunks(&reply).pop().unwrap() } else { reply.json() };
        assert!(error["error"]["message"].as_str().unwrap().contains("'n'"), "{error}");
    }
}

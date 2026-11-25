//! `trit serve` over real sockets: a tiny random model behind the
//! OpenAI-compatible server, driven with raw HTTP requests.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::time::Duration;

use serde_json::{json, Value};

use trit::dtype::DType;
use trit::inference::server::{Server, ServerConfig};
use trit::inference::{ChatTemplate, Generator};
use trit::prelude::*;

const ALPHABET: &str = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,:!?\n";
const CONTEXT: usize = 128;
const KEY: &str = "secret";

fn tokenizer() -> CharTokenizer {
    CharTokenizer::from_text(ALPHABET)
}

/// Start a server on an ephemeral port in a background thread.
fn start() -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        manual_seed(11);
        let tok = tokenizer();
        let model = Transformer::new(TransformerConfig::new(tok.vocab_size(), 32, 2, 4, 2, 256)).unwrap();
        let generator = Generator::with_cache(&model, CONTEXT, DType::F32).unwrap();
        let plain = ChatTemplate::Plain { user: "User: ".into(), assistant: "Assistant:".into() };
        let config = ServerConfig { api_key: Some(KEY.into()), max_tokens: 6, ..ServerConfig::new("tiny", plain) };
        Server::new(generator, &tok, config).run(&listener).unwrap();
    });
    addr
}

struct Reply {
    status: u16,
    head: String,
    body: String,
}

impl Reply {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or_else(|e| panic!("{e}: {}", self.body))
    }

    /// Payloads of the `data:` events.
    fn events(&self) -> Vec<String> {
        self.body.split("\n\n").filter_map(|e| e.strip_prefix("data: ")).map(String::from).collect()
    }
}

fn connect(addr: SocketAddr) -> TcpStream {
    let s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    s
}

/// Read a whole `Connection: close` response, undoing chunked encoding.
fn read_reply(mut s: TcpStream) -> Reply {
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    let (head, body) = raw.split_once("\r\n\r\n").unwrap_or_else(|| panic!("no header end in {raw:?}"));
    let status = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    let body = if head.to_ascii_lowercase().contains("transfer-encoding: chunked") { dechunk(body) } else { body.to_string() };
    Reply { status, head: head.to_string(), body }
}

fn dechunk(mut rest: &str) -> String {
    let mut out = String::new();
    loop {
        let (size, tail) = rest.split_once("\r\n").expect("chunk size line");
        let size = usize::from_str_radix(size, 16).unwrap();
        if size == 0 {
            return out;
        }
        out.push_str(&tail[..size]);
        rest = tail[size..].strip_prefix("\r\n").expect("chunk terminator");
    }
}

fn send(addr: SocketAddr, raw: &str) -> Reply {
    let mut s = connect(addr);
    s.write_all(raw.as_bytes()).unwrap();
    read_reply(s)
}

fn post(addr: SocketAddr, path: &str, body: &Value) -> Reply {
    let body = body.to_string();
    send(
        addr,
        &format!(
            "POST {path} HTTP/1.1\r\nHost: x\r\nauthorization: Bearer {KEY}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        ),
    )
}

fn get(addr: SocketAddr, path: &str) -> Reply {
    send(addr, &format!("GET {path} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {KEY}\r\n\r\n"))
}

fn chat_request(stream: bool) -> Value {
    json!({
        "model": "gpt-4o", "temperature": 0, "max_tokens": 8, "stream": stream,
        "stream_options": { "include_usage": true }, "presence_penalty": 0.5, "tools": [{ "type": "function" }],
        "messages": [
            { "role": "system", "content": "Be brief." },
            { "role": "user", "content": [{ "type": "text", "text": "hi" }] },
        ],
    })
}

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
    let events = reply.events();
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));
    let chunks: Vec<Value> = events[..events.len() - 1].iter().map(|e| serde_json::from_str(e).unwrap()).collect();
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

    let events = post(addr, "/v1/completions", &request(true)).events();
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));
    let chunks: Vec<Value> = events[..events.len() - 1].iter().map(|e| serde_json::from_str(e).unwrap()).collect();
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

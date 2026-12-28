//! `trit serve` test harness: tiny random models behind the OpenAI-compatible
//! server on ephemeral ports, and a raw HTTP client to drive them.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use serde_json::{json, Value};

use trit::dtype::DType;
use trit::inference::server::{Server, ServerConfig};
use trit::inference::{ChatTemplate, Drafter, Generator, MtpDrafter, SpeculationConfig, Speculator, Thinking};
use trit::prelude::*;
use trit::tokenizer::HfBpeTokenizer;

pub const ALPHABET: &str = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,:!?\n";
/// Characters that JSON and the tool-call tags need, for the tool tests.
pub const JSON_CHARS: &str = "{}[]\"\\<>/|_-#()'0123456789";
pub const CONTEXT: usize = 128;
pub const TOOLS_CONTEXT: usize = 2048;
pub const KEY: &str = "secret";

pub fn tokenizer() -> CharTokenizer {
    CharTokenizer::from_text(ALPHABET)
}

/// The Qwen-like byte-level BPE tokenizer of the vision and hybrid test servers.
pub fn qwen_tokenizer() -> HfBpeTokenizer {
    HfBpeTokenizer::from_tokenizer_json(&trit::testing::qwen_like_tokenizer_json()).unwrap()
}

/// The test tokenizer, but its `at`th decoding panics.
pub struct PanicsOnce {
    inner: CharTokenizer,
    decoded: AtomicUsize,
    at: usize,
}

impl PanicsOnce {
    pub fn at(at: usize) -> Self {
        Self { inner: tokenizer(), decoded: AtomicUsize::new(0), at }
    }
}

impl Tokenizer for PanicsOnce {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.inner.encode(text)
    }
    fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        assert_ne!(self.decoded.fetch_add(1, Ordering::SeqCst) + 1, self.at, "a bug while generating");
        self.inner.decode_bytes(ids)
    }
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    fn eos_id(&self) -> Option<u32> {
        self.inner.eos_id()
    }
}

/// How a test server guesses tokens.
#[derive(Clone, Copy, PartialEq)]
pub enum Guesses {
    None,
    /// Prompt lookup and another random model.
    Draft,
    /// Prompt lookup and the model's prediction head.
    Head,
}

/// Bind an ephemeral port and serve it with `run` in a background thread.
pub fn spawn(run: impl FnOnce(&TcpListener) + Send + 'static) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || run(&listener));
    addr
}

/// Start a server for a tiny random model on an ephemeral port in a background
/// thread, decoding speculatively with `guesses`.
pub fn serve(alphabet: String, template: ChatTemplate, context: usize, guesses: Guesses) -> SocketAddr {
    serve_with(move || CharTokenizer::from_text(&alphabet), template, context, guesses)
}

/// [`serve`] with the tokenizer `make_tokenizer` returns.
pub fn serve_with<T: Tokenizer + 'static>(
    make_tokenizer: impl FnOnce() -> T + Send + 'static,
    template: ChatTemplate,
    context: usize,
    guesses: Guesses,
) -> SocketAddr {
    serve_configured(make_tokenizer, template, context, guesses, |config| config)
}

/// [`serve_with`] with the settings `configure` makes of the test defaults.
pub fn serve_configured<T: Tokenizer + 'static>(
    make_tokenizer: impl FnOnce() -> T + Send + 'static,
    template: ChatTemplate,
    context: usize,
    guesses: Guesses,
    configure: impl FnOnce(ServerConfig) -> ServerConfig + Send + 'static,
) -> SocketAddr {
    spawn(move |listener| {
        let tok = make_tokenizer();
        let random_model = |seed| {
            manual_seed(seed);
            let cfg = TransformerConfig { mtp_layers: 1, ..TransformerConfig::new(tok.vocab_size(), 32, 2, 4, 2, context.max(256)) };
            Transformer::new(cfg).unwrap()
        };
        let (model, draft) = (random_model(11), random_model(12));
        let mut generator = Generator::with_cache(&model, context, DType::F32).unwrap();
        let drafter = match guesses {
            Guesses::None => None,
            Guesses::Draft => Some(Drafter::Model(Generator::with_cache(&draft, context, DType::F32).unwrap())),
            Guesses::Head => Some(Drafter::Mtp(MtpDrafter::new(&model, context, DType::F32).unwrap())),
        };
        if drafter.is_some() {
            let cfg = SpeculationConfig { lookup: Some(2), ..SpeculationConfig::default() };
            generator.set_speculator(Some(Speculator::new(cfg, drafter).unwrap())).unwrap();
        }
        let config = configure(ServerConfig { api_key: Some(KEY.into()), max_tokens: 6, ..ServerConfig::new("tiny", template) });
        Server::new(generator, &tok, config).unwrap().run(listener).unwrap();
    })
}

pub fn start() -> SocketAddr {
    serve(ALPHABET.into(), ChatTemplate::Plain { user: "User: ".into(), assistant: "Assistant:".into() }, CONTEXT, Guesses::None)
}

/// A ChatML server whose tokenizer can spell JSON and tool calls.
pub fn start_tools_with(guesses: Guesses) -> SocketAddr {
    serve(format!("{ALPHABET}{JSON_CHARS}"), ChatTemplate::ChatMl { think: Thinking::Unsupported }, TOOLS_CONTEXT, guesses)
}

pub fn start_tools() -> SocketAddr {
    start_tools_with(Guesses::None)
}

#[derive(Debug)]
pub struct Reply {
    pub status: u16,
    pub head: String,
    pub body: String,
}

impl Reply {
    pub fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or_else(|e| panic!("{e}: {}", self.body))
    }

    /// Payloads of the `data:` events.
    pub fn events(&self) -> Vec<String> {
        self.body.split("\n\n").filter_map(|e| e.strip_prefix("data: ")).map(String::from).collect()
    }
}

pub fn connect(addr: SocketAddr) -> TcpStream {
    let s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    s
}

/// Read a whole `Connection: close` response, undoing chunked encoding.
pub fn read_reply(mut s: TcpStream) -> Reply {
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

pub fn send(addr: SocketAddr, raw: &str) -> Reply {
    let mut s = connect(addr);
    s.write_all(raw.as_bytes()).unwrap();
    read_reply(s)
}

pub fn post(addr: SocketAddr, path: &str, body: &Value) -> Reply {
    post_raw(addr, path, &body.to_string())
}

/// [`post`] with the text of the body, whose keys keep their order.
pub fn post_raw(addr: SocketAddr, path: &str, body: &str) -> Reply {
    send(
        addr,
        &format!(
            "POST {path} HTTP/1.1\r\nHost: x\r\nauthorization: Bearer {KEY}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        ),
    )
}

pub fn get(addr: SocketAddr, path: &str) -> Reply {
    send(addr, &format!("GET {path} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {KEY}\r\n\r\n"))
}

pub fn chat_request(stream: bool) -> Value {
    json!({
        "model": "gpt-4o", "temperature": 0, "max_tokens": 8, "stream": stream,
        "stream_options": { "include_usage": true }, "presence_penalty": 0.5,
        "messages": [
            { "role": "system", "content": "Be brief." },
            { "role": "user", "content": [{ "type": "text", "text": "hi" }] },
        ],
    })
}

/// The `data:` events of a streamed OpenAI reply before its final `[DONE]`, parsed.
pub fn stream_chunks(reply: &Reply) -> Vec<Value> {
    let events = reply.events();
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));
    events[..events.len() - 1].iter().map(|e| serde_json::from_str(e).unwrap()).collect()
}

//! `trit serve` over real sockets: a tiny random model behind the
//! OpenAI-compatible server, driven with raw HTTP requests.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::time::Duration;

use serde_json::{json, Value};

use trit::dtype::DType;
use trit::inference::server::{Server, ServerConfig};
use trit::inference::{
    ChatTemplate, DiskConfig, Drafter, Generator, MtpDrafter, PromptCacheConfig, SpeculationConfig, Speculator, Thinking,
};
use trit::prelude::*;

const ALPHABET: &str = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,:!?\n";
/// Characters that JSON and the tool-call tags need, for the tool tests.
const JSON_CHARS: &str = "{}[]\"\\<>/|_-#()'0123456789";
const CONTEXT: usize = 128;
const TOOLS_CONTEXT: usize = 2048;
const KEY: &str = "secret";

fn tokenizer() -> CharTokenizer {
    CharTokenizer::from_text(ALPHABET)
}

/// How a test server guesses tokens.
#[derive(Clone, Copy, PartialEq)]
enum Guesses {
    None,
    /// Prompt lookup and another random model.
    Draft,
    /// Prompt lookup and the model's prediction head.
    Head,
}

/// Start a server for a tiny random model on an ephemeral port in a background
/// thread, decoding speculatively with `guesses`.
fn serve(alphabet: String, template: ChatTemplate, context: usize, guesses: Guesses) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        let tok = CharTokenizer::from_text(&alphabet);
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
        let config = ServerConfig { api_key: Some(KEY.into()), max_tokens: 6, ..ServerConfig::new("tiny", template) };
        Server::new(generator, &tok, config).unwrap().run(&listener).unwrap();
    });
    addr
}

fn start() -> SocketAddr {
    serve(ALPHABET.into(), ChatTemplate::Plain { user: "User: ".into(), assistant: "Assistant:".into() }, CONTEXT, Guesses::None)
}

/// A ChatML server whose tokenizer can spell JSON and tool calls.
fn start_tools_with(guesses: Guesses) -> SocketAddr {
    serve(format!("{ALPHABET}{JSON_CHARS}"), ChatTemplate::ChatMl { think: Thinking::Unsupported }, TOOLS_CONTEXT, guesses)
}

fn start_tools() -> SocketAddr {
    start_tools_with(Guesses::None)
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
        "stream_options": { "include_usage": true }, "presence_penalty": 0.5,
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

fn tools() -> Value {
    json!([
        { "type": "function", "function": { "name": "get_weather", "description": "Weather of a city", "parameters": {
            "type": "object",
            "properties": { "city": { "type": "string" }, "unit": { "enum": ["celsius", "fahrenheit"] }, "days": { "type": "integer" } },
            "required": ["city", "unit"],
            "additionalProperties": false,
        } } },
        { "type": "function", "function": { "name": "now", "parameters": { "type": "object", "properties": {} } } },
    ])
}

fn tool_request(extra: Value) -> Value {
    let mut body = json!({
        "model": "tiny", "max_tokens": 120, "tools": tools(),
        "messages": [{ "role": "system", "content": "Use tools." }, { "role": "user", "content": "Weather in Paris?" }],
    });
    for (k, v) in extra.as_object().unwrap() {
        body[k] = v.clone();
    }
    body
}

/// Check that a tool call is well-formed and fits the schema of `tools()`.
fn check_call(call: &Value) -> (String, Value) {
    assert!(call["id"].as_str().unwrap().starts_with("call_"), "{call}");
    assert_eq!(call["type"], "function");
    let name = call["function"]["name"].as_str().unwrap().to_string();
    let args: Value = serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap_or_else(|e| panic!("{e}: {call}"));
    let o = args.as_object().unwrap_or_else(|| panic!("arguments must be an object: {call}"));
    if name == "get_weather" {
        assert!(o["city"].is_string() && ["celsius", "fahrenheit"].contains(&o["unit"].as_str().unwrap()), "{args}");
        assert!(o.keys().all(|k| ["city", "unit", "days"].contains(&k.as_str())), "{args}");
        assert!(o.get("days").is_none_or(Value::is_i64), "{args}");
    } else {
        assert_eq!(name, "now");
    }
    (name, args)
}

#[test]
fn required_tool_choice_always_gives_well_formed_calls() {
    let addr = start_tools();
    // Even a random model writes valid calls under the constraint, whatever it samples.
    for seed in 0..6 {
        for parallel in [true, false] {
            let body =
                tool_request(json!({ "tool_choice": "required", "temperature": 1.0, "seed": seed, "parallel_tool_calls": parallel }));
            let reply = post(addr, "/v1/chat/completions", &body);
            assert_eq!(reply.status, 200, "{}", reply.body);
            let v = reply.json();
            let message = &v["choices"][0]["message"];
            let calls = message["tool_calls"].as_array().unwrap_or_else(|| panic!("no tool calls: {v}"));
            assert!(!calls.is_empty() && (parallel || calls.len() == 1), "{v}");
            calls.iter().for_each(|c| drop(check_call(c)));
            assert!(["tool_calls", "length"].contains(&v["choices"][0]["finish_reason"].as_str().unwrap()), "{v}");
            assert!(v["usage"]["completion_tokens"].as_u64().unwrap() <= 120);
        }
    }
    // A named function, greedy.
    let body = tool_request(json!({ "tool_choice": { "type": "function", "function": { "name": "now" } }, "temperature": 0 }));
    let v = post(addr, "/v1/chat/completions", &body).json();
    let calls = v["choices"][0]["message"]["tool_calls"].as_array().unwrap();
    assert_eq!(check_call(&calls[0]).0, "now");
    assert!(calls.iter().all(|c| c["function"]["name"] == "now"));
}

#[test]
fn streamed_tool_calls_match_the_whole_reply() {
    let addr = start_tools();
    let body = tool_request(json!({ "tool_choice": "required", "temperature": 0, "parallel_tool_calls": false }));
    let whole = post(addr, "/v1/chat/completions", &body).json();
    let mut streamed = body.clone();
    streamed["stream"] = json!(true);
    let events = post(addr, "/v1/chat/completions", &streamed).events();
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));
    let chunks: Vec<Value> = events[..events.len() - 1].iter().map(|e| serde_json::from_str(e).unwrap()).collect();
    let deltas: Vec<&Value> = chunks.iter().map(|c| &c["choices"][0]["delta"]).collect();
    let parts: Vec<&Value> = deltas.iter().filter_map(|d| d["tool_calls"].as_array()).flatten().collect();
    // The first piece names the function, later ones carry argument text.
    assert!(parts[0]["id"].as_str().unwrap().starts_with("call_") && parts[0]["function"]["name"].is_string());
    assert!(parts[1..].iter().all(|p| p["id"].is_null() && p["function"]["name"].is_null() && p["index"] == 0));
    let args: String = parts.iter().filter_map(|p| p["function"]["arguments"].as_str()).collect();
    let call = &whole["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(
        (parts[0]["function"]["name"].as_str(), args.as_str()),
        (call["function"]["name"].as_str(), call["function"]["arguments"].as_str().unwrap())
    );
    // No tool-call markup leaks into the content.
    let content: String = deltas.iter().filter_map(|d| d["content"].as_str()).collect();
    assert!(!content.contains("tool_call"), "{content:?}");
    let finish = chunks.iter().rev().find_map(|c| c["choices"][0]["finish_reason"].as_str()).unwrap();
    assert_eq!(finish, whole["choices"][0]["finish_reason"]);
}

#[test]
fn auto_and_none_tool_choices() {
    let addr = start_tools();
    for seed in 0..4 {
        let v = post(addr, "/v1/chat/completions", &tool_request(json!({ "temperature": 1.0, "seed": seed }))).json();
        let message = &v["choices"][0]["message"];
        // Whatever the model chose, calls are well-formed and the text is free of markup.
        for call in message["tool_calls"].as_array().into_iter().flatten() {
            check_call(call);
        }
        assert!(message["content"].as_str().is_none_or(|c| !c.contains("<tool_call>")), "{v}");
        let none =
            post(addr, "/v1/chat/completions", &tool_request(json!({ "temperature": 1.0, "seed": seed, "tool_choice": "none" }))).json();
        assert!(none["choices"][0]["message"]["tool_calls"].is_null(), "{none}");
    }
    let bad =
        post(addr, "/v1/chat/completions", &tool_request(json!({ "tool_choice": { "type": "function", "function": { "name": "rm" } } })));
    assert_eq!(bad.status, 400);
    assert!(bad.json()["error"]["message"].as_str().unwrap().contains("rm"));
}

#[test]
fn json_response_formats_always_parse() {
    let addr = start_tools();
    let schema = json!({ "type": "object", "properties": { "answer": { "type": "string" }, "score": { "type": "number" } }, "required": ["score"], "additionalProperties": false });
    for seed in 0..6 {
        for format in [json!({ "type": "json_object" }), json!({ "type": "json_schema", "json_schema": { "name": "s", "schema": schema } })]
        {
            let body = json!({
                "messages": [{ "role": "user", "content": "Rate it." }], "max_tokens": 40, "temperature": 1.0, "seed": seed,
                "response_format": format,
            });
            let v = post(addr, "/v1/chat/completions", &body).json();
            let content = v["choices"][0]["message"]["content"].as_str().unwrap_or_else(|| panic!("{v}"));
            let parsed: Value = serde_json::from_str(content).unwrap_or_else(|e| panic!("{e}: {content:?}"));
            assert!(parsed.is_object(), "{content}");
            if format["type"] == "json_schema" {
                assert!(
                    parsed["score"].is_number() && parsed.as_object().unwrap().keys().all(|k| k == "answer" || k == "score"),
                    "{content}"
                );
            }
        }
    }
}

#[test]
fn tool_conversations_reuse_the_prompt_cache() {
    let addr = start_tools();
    let first = post(
        addr,
        "/v1/chat/completions",
        &tool_request(json!({ "tool_choice": "required", "temperature": 0, "parallel_tool_calls": false })),
    )
    .json();
    let call = first["choices"][0]["message"]["tool_calls"][0].clone();
    let mut next = tool_request(json!({ "temperature": 0, "max_tokens": 4 }));
    let messages = next["messages"].as_array_mut().unwrap();
    messages.push(json!({ "role": "assistant", "content": null, "tool_calls": [call] }));
    messages.push(json!({ "role": "tool", "tool_call_id": call["id"], "content": "18 C" }));
    let v = post(addr, "/v1/chat/completions", &next).json();
    // The system prompt with the tools and the user turn are still cached.
    let cached = v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
    assert!(cached > 500, "{v}");
    assert!(v["usage"]["prompt_tokens"].as_u64().unwrap() > cached);
}

/// A ChatML server for a tiny random vision-language model with a Qwen-like
/// tokenizer; `vision: false` drops its vision tower.
fn start_vision(vision: bool) -> SocketAddr {
    use trit::testing::{qwen_like_tokenizer_json, tiny_vision_config};
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        manual_seed(12);
        let tok = trit::tokenizer::HfBpeTokenizer::from_tokenizer_json(&qwen_like_tokenizer_json()).unwrap();
        let mut cfg = tiny_vision_config(false);
        if !vision {
            cfg.vision = None;
        }
        let model = Transformer::new(cfg).unwrap();
        let generator = Generator::with_cache(&model, 256, DType::F32).unwrap();
        let template = ChatTemplate::ChatMl { think: Thinking::Unsupported };
        let config = ServerConfig { api_key: Some(KEY.into()), ..ServerConfig::new("tiny-vl", template) };
        Server::new(generator, &tok, config).unwrap().run(&listener).unwrap();
    });
    addr
}

/// `data:image/png;base64,…` of a test image coloured by `seed`.
fn png_url(seed: u8) -> String {
    const DIGITS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let file = trit::testing::png(24, 16, |x, y| [(x * 9) as u8 ^ seed, (y * 13) as u8, seed]);
    let mut out = String::from("data:image/png;base64,");
    for chunk in file.chunks(3) {
        let n = chunk.iter().fold(0u32, |acc, &b| acc << 8 | b as u32) << (8 * (3 - chunk.len()));
        for i in 0..4 {
            out.push(if i <= chunk.len() { DIGITS[(n >> (18 - 6 * i)) as usize & 63] as char } else { '=' });
        }
    }
    out
}

fn image_part(url: &str) -> Value {
    json!({ "type": "image_url", "image_url": { "url": url } })
}

fn vision_request(content: Value) -> Value {
    json!({ "temperature": 0, "max_tokens": 3, "messages": [{ "role": "user", "content": content }] })
}

#[test]
fn chat_completions_read_data_url_images() {
    let addr = start_vision(true);
    assert_eq!(get(addr, "/v1/models").json()["data"][0]["meta"]["vision"], true);
    let tok = trit::tokenizer::HfBpeTokenizer::from_tokenizer_json(&trit::testing::qwen_like_tokenizer_json()).unwrap();
    // 24×16 pixels: a 4×6 grid of 4×4 patches, merged 2×2 into 6 image tokens.
    let rendered = "<|im_start|>user\nWhat is it?<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n";
    let prompt_tokens = tok.encode(rendered).len() as u64 + 5;
    let image_start = tok.encode("<|im_start|>user\nWhat is it?<|vision_start|>").len() as u64;
    let a = vision_request(json!([{ "type": "text", "text": "What is it?" }, image_part(&png_url(1))]));
    let first = post(addr, "/v1/chat/completions", &a);
    assert_eq!(first.status, 200, "{}", first.body);
    let first = first.json();
    assert_eq!(first["usage"]["prompt_tokens"], prompt_tokens);
    // The same image again: the whole prompt but its last token comes from the cache.
    let again = post(addr, "/v1/chat/completions", &a).json();
    assert_eq!(again["usage"]["prompt_tokens_details"]["cached_tokens"], prompt_tokens - 1);
    assert_eq!(again["choices"][0]["message"], first["choices"][0]["message"]);
    // Another image with the same token ids: only the text before it is reused.
    let b = vision_request(json!([{ "type": "text", "text": "What is it?" }, image_part(&png_url(99))]));
    let other = post(addr, "/v1/chat/completions", &b).json();
    assert_eq!(other["usage"]["prompt_tokens"], prompt_tokens);
    assert_eq!(other["usage"]["prompt_tokens_details"]["cached_tokens"], image_start);

    // Several images, also in earlier turns.
    let conversation = json!({ "temperature": 0, "max_tokens": 2, "messages": [
        { "role": "user", "content": [image_part(&png_url(1)), { "type": "text", "text": "and" }, image_part(&png_url(2))] },
        { "role": "assistant", "content": "ok" },
        { "role": "user", "content": [image_part(&png_url(3)), "which one?"] },
    ]});
    let reply = post(addr, "/v1/chat/completions", &conversation);
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert!(reply.json()["usage"]["prompt_tokens"].as_u64().unwrap() > 3 * 6);

    for (content, error) in [
        (json!([image_part("https://example.com/cat.png")]), "data URL"),
        (json!([image_part("data:image/png;base64,AAAA")]), "unsupported image format"),
        (json!([image_part("/etc/hosts")]), "not enabled"),
        (json!("literal <|vision_start|><|image_pad|><|vision_end|>"), "placeholders"),
    ] {
        let r = post(addr, "/v1/chat/completions", &vision_request(content));
        assert_eq!(r.status, 400, "{}", r.body);
        assert!(r.json()["error"]["message"].as_str().unwrap().contains(error), "{}", r.body);
    }
    let system = json!({ "messages": [{ "role": "system", "content": [image_part(&png_url(1))] }, { "role": "user", "content": "hi" }] });
    assert!(post(addr, "/v1/chat/completions", &system).json()["error"]["message"].as_str().unwrap().contains("system"));
}

#[test]
fn text_models_refuse_images() {
    let addr = start_vision(false);
    assert_eq!(get(addr, "/v1/models").json()["data"][0]["meta"]["vision"], false);
    let r = post(addr, "/v1/chat/completions", &vision_request(json!([image_part(&png_url(1)), "hi"])));
    assert_eq!(r.status, 400);
    assert!(r.json()["error"]["message"].as_str().unwrap().contains("no vision tower"), "{}", r.body);
    let text = post(addr, "/v1/chat/completions", &vision_request(json!("hi")));
    assert_eq!(text.status, 200, "{}", text.body);
}

/// `v` without the (random) `id` fields of tool calls.
fn without_ids(mut v: Value) -> Value {
    match &mut v {
        Value::Object(o) => {
            o.remove("id");
            o.values_mut().for_each(|x| *x = without_ids(x.take()));
        }
        Value::Array(a) => a.iter_mut().for_each(|x| *x = without_ids(x.take())),
        _ => {}
    }
    v
}

#[test]
fn speculative_decoding_gives_the_same_replies() {
    // A fresh plain server each time: its prompt cache would otherwise hold
    // the requests of the round before, and report them as cached.
    for guesses in [Guesses::Draft, Guesses::Head] {
        same_replies(start_tools_with(Guesses::None), start_tools_with(guesses));
    }
}

/// `speculative` replies to a few requests as `plain` does.
fn same_replies(plain: SocketAddr, speculative: SocketAddr) {
    let requests = [
        chat_request(false),
        tool_request(json!({ "tool_choice": "required", "temperature": 0 })),
        tool_request(json!({ "temperature": 0, "max_tokens": 30, "response_format": { "type": "json_object" } })),
        json!({ "prompt": "abc abc abc abc", "temperature": 0, "max_tokens": 24 }),
    ];
    for (i, body) in requests.iter().enumerate() {
        let path = if body["prompt"].is_string() { "/v1/completions" } else { "/v1/chat/completions" };
        for stream in [false, true] {
            let mut body = body.clone();
            body["stream"] = json!(stream);
            let (want, got) = (post(plain, path, &body), post(speculative, path, &body));
            assert_eq!(got.status, 200, "{}", got.body);
            if stream {
                // The same pieces of text arrive (ids and timestamps differ).
                let content = |r: &Reply| -> Vec<Value> {
                    let events = r.events();
                    let chunks = events.iter().filter_map(|e| serde_json::from_str::<Value>(e).ok());
                    chunks.map(|c| without_ids(c["choices"].clone())).collect()
                };
                assert_eq!(content(&got), content(&want), "request {i}");
            } else {
                let (want, got) = (want.json(), got.json());
                assert_eq!(without_ids(got["choices"].clone()), without_ids(want["choices"].clone()), "request {i}");
                assert_eq!(got["usage"], want["usage"], "request {i}");
                assert_eq!(want["timings"]["draft_n"], 0);
                assert!(got["timings"]["draft_n"].as_u64().unwrap() > 0, "request {i}: {got}");
            }
        }
    }
}

/// A ChatML server for a tiny random hybrid (Gated DeltaNet) model with a
/// Qwen-like tokenizer, caching prompts as `cache` says, after warming up
/// with the chat request `warm`.
fn start_hybrid(cache: PromptCacheConfig, warm: Option<Value>) -> SocketAddr {
    use trit::testing::{qwen_like_tokenizer_json, tiny_hybrid_config};
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        let tok = trit::tokenizer::HfBpeTokenizer::from_tokenizer_json(&qwen_like_tokenizer_json()).unwrap();
        manual_seed(14);
        let model = Transformer::new(tiny_hybrid_config(tok.vocab_size(), 1024)).unwrap();
        let generator = Generator::with_cache(&model, 1024, DType::F32).unwrap();
        let template = ChatTemplate::ChatMl { think: Thinking::Unsupported };
        let config = ServerConfig { api_key: Some(KEY.into()), cache, ..ServerConfig::new("tiny-hybrid", template) };
        let mut server = Server::new(generator, &tok, config).unwrap();
        if let Some(body) = warm {
            server.warm(body.to_string().as_bytes()).unwrap();
        }
        server.run(&listener).unwrap();
    });
    addr
}

fn memory_cache(slots: usize) -> PromptCacheConfig {
    PromptCacheConfig { slots, ram_bytes: 1 << 30, disk: None }
}

/// A conversation: a system prompt and `turns` user messages, each answered by `replies`.
fn conversation(system: &str, turns: &[&str], replies: &[String]) -> Value {
    let mut messages = vec![json!({ "role": "system", "content": system })];
    for (i, turn) in turns.iter().enumerate() {
        messages.push(json!({ "role": "user", "content": turn }));
        if let Some(reply) = replies.get(i) {
            messages.push(json!({ "role": "assistant", "content": reply }));
        }
    }
    json!({ "temperature": 0, "max_tokens": 4, "messages": messages })
}

/// `(prompt tokens, cached tokens, reply)` of a chat request.
fn usage(addr: SocketAddr, body: &Value) -> (u64, u64, String) {
    let v = post(addr, "/v1/chat/completions", body).json();
    let u = &v["usage"];
    let reply = v["choices"][0]["message"]["content"].as_str().unwrap_or_default().to_string();
    (u["prompt_tokens"].as_u64().unwrap(), u["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap(), reply)
}

const AGENT_SYSTEM: &str = "You are a coding agent. Read files before editing them, keep changes minimal, run the tests.";
const TITLE_SYSTEM: &str = "Write a title of three to five words for the conversation.";
/// Tokens of the reply header `<|im_start|>assistant\n` before which the last checkpoint sits.
const REPLY_HEADER: u64 = 11;

#[test]
fn interleaved_conversations_keep_their_prompt_cache() {
    // Turn by turn, an agent's conversation alternates with title requests
    // and with a second conversation on another system prompt.
    let run = |addr: SocketAddr| {
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let turns = ["fix the failing test", "now run the linter", "commit nothing yet"];
        let mut cached = Vec::new();
        for i in 0..turns.len() {
            let (pa, ca, ra) = usage(addr, &conversation(AGENT_SYSTEM, &turns[..=i], &a));
            usage(addr, &conversation(TITLE_SYSTEM, &[turns[i]], &[]));
            let (pb, cb, rb) = usage(addr, &conversation("You answer questions about Rust.", &turns[..=i], &b));
            cached.push(((pa, ca), (pb, cb)));
            a.push(ra);
            b.push(rb);
        }
        cached
    };
    let with_slots = run(start_hybrid(memory_cache(4), None));
    for (i, w) in with_slots.windows(2).enumerate() {
        let (((pa, _), (pb, _)), ((_, ca), (_, cb))) = (w[0], w[1]);
        // Everything up to the previous reply header is reused, for both conversations.
        assert_eq!((ca, cb), (pa - REPLY_HEADER, pb - REPLY_HEADER), "turn {}", i + 1);
    }
    // With a single cached context, each request evicts the other conversations.
    let single = run(start_hybrid(memory_cache(0), None));
    assert!(single[1..].iter().all(|&((_, ca), (_, cb))| ca < 8 && cb < 8), "{single:?}");
}

#[test]
fn the_prompt_cache_survives_restarts_and_warms_up() {
    let dir = trit::testing::TempDir::new("server-prompt-cache");
    let on_disk = || PromptCacheConfig {
        disk: Some(DiskConfig { dir: dir.path().to_path_buf(), max_bytes: 1 << 30, min_tokens: 64 }),
        ..memory_cache(2)
    };
    let system = AGENT_SYSTEM.repeat(2);
    let first = conversation(&system, &["fix the failing test"], &[]);
    let (prompt, cached, reply) = usage(start_hybrid(on_disk(), None), &first);
    assert_eq!(cached, 0);
    // The context is written in the background.
    let files = || std::fs::read_dir(dir.path()).unwrap().flat_map(|d| std::fs::read_dir(d.unwrap().path()).unwrap());
    let saved = || files().filter(|f| f.as_ref().unwrap().path().extension().is_some_and(|e| e == "ctx")).count();
    for _ in 0..600 {
        if saved() > 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    // A restarted server resumes the conversation from the file.
    let next = conversation(&system, &["fix the failing test", "run the linter"], &[reply]);
    let (_, cached, _) = usage(start_hybrid(on_disk(), None), &next);
    assert_eq!(cached, prompt - REPLY_HEADER);
    // A server warmed up with the system prompt starts from it.
    let warm = conversation(&system, &[], &[]);
    let (_, cached, _) = usage(start_hybrid(memory_cache(2), Some(warm)), &next);
    let system_turn = trit::tokenizer::HfBpeTokenizer::from_tokenizer_json(&trit::testing::qwen_like_tokenizer_json())
        .unwrap()
        .encode(&format!("<|im_start|>system\n{system}<|im_end|>\n"))
        .len() as u64;
    assert_eq!(cached, system_turn);
}

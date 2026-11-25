//! `trit serve`: a minimal HTTP completion server.
//!
//! Endpoints:
//! * `GET  /health`
//! * `GET  /v1/models`
//! * `POST /v1/completions` — OpenAI-style (`prompt`, `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stop`)
//! * `POST /completion` — llama.cpp-style (`prompt`, `n_predict`, ...)

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{SystemTime, UNIX_EPOCH};

use clap::Args;
use serde_json::{json, Value};

use super::common::{describe, ModelArgs, SamplingArgs};
use trit::inference::{GenerationConfig, Generator, StopReason};
use trit::models::Transformer;
use trit::tokenizer::{AnyTokenizer, Tokenizer};
use trit::{Result, TritError};

const MAX_BODY: usize = 8 << 20;

#[derive(Args)]
pub struct ServeArgs {
    #[command(flatten)]
    pub model: ModelArgs,
    #[command(flatten)]
    pub sampling: SamplingArgs,
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    #[arg(long, default_value_t = 8080)]
    pub port: u16,
    /// Default number of tokens to generate.
    #[arg(short = 'n', long = "n-predict", default_value_t = 128)]
    pub n_predict: usize,
}

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_request(stream: &mut TcpStream) -> std::io::Result<Request> {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_string();
    let path = parts.next().unwrap_or("/").to_string();
    let mut length = 0usize;
    loop {
        let mut header = String::new();
        if reader.read_line(&mut header)? == 0 || header.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = header.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                length = v.trim().parse().unwrap_or(0).min(MAX_BODY);
            }
        }
    }
    let mut body = vec![0u8; length];
    reader.read_exact(&mut body)?;
    Ok(Request { method, path, body })
}

fn respond(stream: &mut TcpStream, status: u16, body: &Value) -> std::io::Result<()> {
    let text = body.to_string();
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Internal Server Error",
    };
    write!(
        stream,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n{text}",
        text.len()
    )
}

/// Request fields shared by both completion dialects.
struct CompletionRequest {
    prompt: String,
    max_tokens: usize,
    stop: Vec<String>,
    cfg: GenerationConfig,
}

struct Server<'a> {
    model: &'a Transformer,
    tok: &'a AnyTokenizer,
    defaults: &'a ServeArgs,
    name: String,
}

impl Server<'_> {
    fn parse(&self, body: &Value, max_key: &str) -> Result<CompletionRequest> {
        let prompt = body["prompt"].as_str().ok_or_else(|| TritError::config("'prompt' must be a string"))?.to_string();
        let mut sampling = self.defaults.sampling.config();
        let f = |k: &str| body[k].as_f64().map(|v| v as f32);
        sampling.temperature = f("temperature").unwrap_or(sampling.temperature);
        sampling.top_p = f("top_p").unwrap_or(sampling.top_p);
        sampling.min_p = f("min_p").unwrap_or(sampling.min_p);
        sampling.repetition_penalty = f("repeat_penalty").or(f("repetition_penalty")).unwrap_or(sampling.repetition_penalty);
        sampling.top_k = body["top_k"].as_u64().map_or(sampling.top_k, |v| v as usize);
        sampling.seed = body["seed"].as_u64().or(sampling.seed);
        let max_tokens = body[max_key].as_u64().map_or(self.defaults.n_predict, |v| v as usize);
        let stop = match &body["stop"] {
            Value::String(s) => vec![s.clone()],
            Value::Array(a) => a.iter().filter_map(|v| v.as_str().map(String::from)).collect(),
            _ => Vec::new(),
        };
        let cfg = GenerationConfig { max_new_tokens: max_tokens, sampling, eos_id: self.tok.eos_id(), stop_tokens: Vec::new() };
        Ok(CompletionRequest { prompt, max_tokens, stop, cfg })
    }

    /// Returns `(text, prompt tokens, generated tokens, finish reason, timings)`.
    fn complete(&self, req: &CompletionRequest) -> Result<(String, usize, usize, &'static str, Value)> {
        let mut ids = self.tok.encode(&req.prompt);
        if ids.is_empty() {
            ids.extend(self.tok.eos_id());
        }
        let ctx = (ids.len() + req.max_tokens).min(self.model.config().max_seq_len);
        if ids.len() >= ctx {
            return Err(TritError::config(format!("prompt of {} tokens exceeds the context of {ctx}", ids.len())));
        }
        let mut gen = Generator::new(self.model, ctx)?;
        let mut bytes = Vec::new();
        let mut hit_stop = false;
        let out = gen.generate(&ids, &req.cfg, |t| {
            bytes.extend(self.tok.decode_bytes(&[t]));
            hit_stop = req.stop.iter().any(|s| String::from_utf8_lossy(&bytes).contains(s.as_str()));
            !hit_stop
        })?;
        let mut text = String::from_utf8_lossy(&bytes).into_owned();
        if let Some(pos) = req.stop.iter().filter_map(|s| text.find(s.as_str())).min() {
            text.truncate(pos);
        }
        let finish = match out.stop {
            StopReason::MaxTokens | StopReason::ContextFull => "length",
            StopReason::StopToken | StopReason::Callback => "stop",
        };
        let s = &out.stats;
        let timings = json!({
            "prompt_n": s.prompt_tokens, "prompt_ms": s.prefill_secs * 1e3, "prompt_per_second": s.prefill_tokens_per_sec(),
            "predicted_n": s.generated_tokens, "predicted_ms": s.decode_secs * 1e3, "predicted_per_second": s.decode_tokens_per_sec(),
        });
        Ok((text, ids.len(), out.tokens.len(), finish, timings))
    }

    fn handle(&self, req: &Request) -> (u16, Value) {
        let body = || serde_json::from_slice::<Value>(&req.body).map_err(TritError::from);
        let result = match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/health") => Ok(json!({ "status": "ok" })),
            ("GET", "/v1/models") => Ok(json!({ "object": "list", "data": [{ "id": self.name, "object": "model", "owned_by": "trit" }] })),
            ("POST", "/v1/completions") => body().and_then(|b| self.parse(&b, "max_tokens")).and_then(|r| {
                let (text, p, c, finish, _) = self.complete(&r)?;
                let created = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
                Ok(json!({
                    "id": format!("cmpl-{created}"), "object": "text_completion", "created": created, "model": self.name,
                    "choices": [{ "text": text, "index": 0, "finish_reason": finish }],
                    "usage": { "prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c },
                }))
            }),
            ("POST", "/completion") => body().and_then(|b| self.parse(&b, "n_predict")).and_then(|r| {
                let (text, p, c, finish, timings) = self.complete(&r)?;
                Ok(json!({ "content": text, "tokens_evaluated": p, "tokens_predicted": c, "stop_type": finish, "timings": timings }))
            }),
            _ => return (404, json!({ "error": format!("no route for {} {}", req.method, req.path) })),
        };
        match result {
            Ok(v) => (200, v),
            Err(e @ (TritError::Config(_) | TritError::Json(_))) => (400, json!({ "error": e.to_string() })),
            Err(e) => (500, json!({ "error": e.to_string() })),
        }
    }
}

pub fn serve(a: ServeArgs) -> Result<()> {
    let (model, tok) = a.model.load_for_inference()?;
    let name = a.model.model.file_stem().map_or_else(|| "trit".to_string(), |s| s.to_string_lossy().into_owned());
    let listener = TcpListener::bind((a.host.as_str(), a.port))?;
    eprintln!("model: {}\nlistening on http://{}:{}", describe(&model), a.host, a.port);
    let server = Server { model: &model, tok: &tok, defaults: &a, name };
    for conn in listener.incoming() {
        let mut stream = match conn {
            Ok(s) => s,
            Err(e) => {
                eprintln!("connection failed: {e}");
                continue;
            }
        };
        let req = match read_request(&mut stream) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("bad request: {e}");
                continue;
            }
        };
        let (status, body) = server.handle(&req);
        eprintln!("{} {} → {status}", req.method, req.path);
        if let Err(e) = respond(&mut stream, status, &body) {
            eprintln!("write failed: {e}");
        }
    }
    Ok(())
}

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

use super::common::{describe, CacheArgs, ModelArgs, SamplingArgs};
use trit::inference::{GenerationConfig, StopReason};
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
    #[command(flatten)]
    pub cache: CacheArgs,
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
        let sampling = self.defaults.sampling.config().with_overrides(body)?;
        let max_tokens = body[max_key].as_u64().map_or(self.defaults.n_predict, |v| v as usize);
        let stop = match &body["stop"] {
            Value::String(s) => vec![s.clone()],
            Value::Array(a) => a.iter().filter_map(|v| v.as_str().map(String::from)).collect(),
            _ => Vec::new(),
        };
        Ok(CompletionRequest { prompt, stop, cfg: GenerationConfig::for_tokenizer(max_tokens, sampling, self.tok, false) })
    }

    /// Returns `(text, prompt tokens, generated tokens, finish reason, timings)`.
    fn complete(&self, req: &CompletionRequest) -> Result<(String, usize, usize, &'static str, Value)> {
        let ids = self.tok.encode_prompt(&req.prompt)?;
        let mut gen = self.defaults.cache.generator(self.model, req.cfg.context_for(ids.len(), self.model.config().max_seq_len)?)?;
        let out = gen.generate_text(self.tok, &ids, &req.cfg, &req.stop, |_| {})?;
        let g = &out.generation;
        let finish = match g.stop {
            StopReason::MaxTokens | StopReason::ContextFull => "length",
            StopReason::StopToken | StopReason::Callback => "stop",
        };
        let s = &g.stats;
        let timings = json!({
            "prompt_n": s.prompt_tokens, "prompt_ms": s.prefill_secs * 1e3, "prompt_per_second": s.prefill_tokens_per_sec(),
            "predicted_n": s.generated_tokens, "predicted_ms": s.decode_secs * 1e3, "predicted_per_second": s.decode_tokens_per_sec(),
        });
        Ok((out.text, ids.len(), g.tokens.len(), finish, timings))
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

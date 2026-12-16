//! OpenAI-compatible HTTP completion server.
//!
//! Endpoints (the `/v1` prefix is optional):
//! * `GET  /health`
//! * `GET  /v1/models`, `GET /v1/models/{id}`
//! * `POST /v1/chat/completions` — OpenAI chat, streamed or not, with tool
//!   calling (`tools`, `tool_choice`, `parallel_tool_calls`) and JSON
//!   replies (`response_format`), both enforced by constrained decoding
//!   ([`crate::inference::tools`])
//! * `POST /v1/completions` — OpenAI text completion, streamed or not
//! * `POST /completion` — llama.cpp style (`prompt`, `n_predict`, ...)
//!
//! Every connection is read on its own thread, which also answers what needs
//! no model; generation requests are served one at a time by one persistent
//! [`Generator`]: on a small CPU, decoding two requests in parallel would
//! only slow both down.
//! Coding assistants resend the whole conversation every turn, so the KV
//! cache of the longest common prefix with an earlier request is reused and
//! only the new tail is processed: from the generator's live context, from
//! other conversations' contexts kept in memory, or from files that survive
//! restarts ([`PromptCache`]). `usage.prompt_tokens_details.cached_tokens`
//! reports the reused tokens.

pub mod api;
mod front;
pub mod http;
pub mod images;

use std::net::{TcpListener, TcpStream};
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use self::api::{CallStyle, ChatDialect, ChatRequest, Dialect, Finished, LlamaDialect, Meta, Params, Prompt, TextDialect};
use self::front::{Endpoint, Front, Incoming};
use self::http::{ChunkedResponse, EventStream, HttpError, Request};
use self::images::ImageLimits;
use crate::inference::tools::{Body, ReplyConstraint, ReplySpec};
use crate::inference::{
    no_vision, ChatTemplate, Constraint, GenerationConfig, Generator, ImageSpan, MultimodalPrompt, PromptCache, PromptCacheConfig,
    SamplingConfig,
};
use crate::memory::format_bytes;
use crate::tokenizer::Tokenizer;
use crate::{Result, TritError};

/// Server settings.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Model name reported by `/v1/models` and in responses (requests may name any model).
    pub model_id: String,
    /// Layout of chat conversations.
    pub template: ChatTemplate,
    /// Sampling used unless a request overrides it.
    pub sampling: SamplingConfig,
    /// Token limit of text completions that do not set one. Chat
    /// completions run to the end of the reply, bounded by the context.
    pub max_tokens: usize,
    /// When set, requests must carry `Authorization: Bearer <key>` (or `x-api-key`).
    pub api_key: Option<String>,
    /// Read and write timeout of client connections.
    pub io_timeout: Duration,
    /// Log one line per request to stderr.
    pub log: bool,
    /// Limits of images in chat requests (vision-language models).
    pub images: ImageLimits,
    /// Contexts kept for reuse besides the live one.
    pub cache: PromptCacheConfig,
}

impl ServerConfig {
    pub fn new(model_id: impl Into<String>, template: ChatTemplate) -> Self {
        Self {
            model_id: model_id.into(),
            template,
            sampling: SamplingConfig::DEFAULT,
            max_tokens: 128,
            api_key: None,
            io_timeout: Duration::from_secs(60),
            log: false,
            images: ImageLimits::default(),
            cache: PromptCacheConfig::default(),
        }
    }
}

/// Outcome of an endpoint: a JSON body to send, `None` once a stream was written, or a failure.
type Answer = std::result::Result<Option<Value>, Failure>;

/// Status of a request that was answered.
type Status = u16;

/// The completion server: owns the generator whose KV cache persists across
/// requests, and the contexts kept besides.
pub struct Server<'m> {
    generator: Generator<'m>,
    cache: PromptCache,
    tokenizer: &'m dyn Tokenizer,
    config: ServerConfig,
    /// Start time, reported as the model's `created`.
    started: u64,
    requests: u64,
    /// A response (an event stream or a chunked body) was started for the current request.
    streaming: bool,
}

/// Generated text pieces between checks that a non-streaming client is still there.
const PEER_CHECK_INTERVAL: usize = 16;

/// A failed request: HTTP status, OpenAI error type and message.
struct Failure(Status, &'static str, String);

impl Failure {
    fn bad(message: impl Into<String>) -> Self {
        Self(400, "invalid_request_error", message.into())
    }
}

impl From<TritError> for Failure {
    fn from(e: TritError) -> Self {
        match e {
            TritError::Config(m) => Self::bad(m),
            TritError::Json(e) => Self::bad(format!("invalid JSON: {e}")),
            e => Self(500, "server_error", e.to_string()),
        }
    }
}

impl From<HttpError> for Failure {
    fn from(e: HttpError) -> Self {
        let kind = if e.status >= 500 { "server_error" } else { "invalid_request_error" };
        Self(e.status, kind, e.message)
    }
}

/// A tokenized request ready to run.
struct Job {
    ids: Vec<u32>,
    cfg: GenerationConfig,
    stops: Vec<String>,
    stream: bool,
    /// Start of the reply that ends the prompt; reported as generated text.
    prefill: String,
    /// What the generated tokens must satisfy (after the prefill).
    constraint: Option<ReplyConstraint>,
    /// Images filling pad tokens of `ids`.
    images: Vec<ImageSpan>,
}

fn unix_time() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

impl<'m> Server<'m> {
    /// Serve with `generator`, whose context capacity bounds every request
    /// (fails for invalid default sampling settings or when the prompt cache
    /// directory cannot be opened).
    pub fn new(generator: Generator<'m>, tokenizer: &'m dyn Tokenizer, config: ServerConfig) -> Result<Self> {
        // Requests override these defaults; they could not fix an invalid one.
        config.sampling.validate()?;
        let cache = PromptCache::new(config.cache.clone(), &generator)?;
        Ok(Self { generator, cache, tokenizer, config, started: unix_time(), requests: 0, streaming: false })
    }

    pub fn config(&self) -> &ServerConfig {
        &self.config
    }

    pub fn prompt_cache(&self) -> &PromptCache {
        &self.cache
    }

    /// Process the prompt of a chat request (a `/v1/chat/completions`
    /// body, e.g. an agent's system prompt and tools) without generating,
    /// so that requests starting with it find it cached; returns the
    /// prompt's length and how many of its tokens were cached already.
    pub fn warm(&mut self, body: &[u8]) -> Result<(usize, usize)> {
        let (mut job, _) = self.chat_job(body).map_err(|f| TritError::config(f.2))?;
        job.cfg.max_new_tokens = 0;
        let done = self.generate(&job, |_| true)?;
        self.cache.flush();
        Ok((done.prompt_tokens, done.cached_tokens))
    }

    pub fn context_capacity(&self) -> usize {
        self.generator.context_capacity()
    }

    /// Serve connections forever: each is read on its own thread, and
    /// generation requests are answered here, one at a time.
    pub fn run(&mut self, listener: &TcpListener) -> Result<()> {
        let front = Front {
            api_key: self.config.api_key.clone(),
            io_timeout: self.config.io_timeout,
            log: self.config.log,
            model_card: self.model_card(),
        };
        // Unbuffered: a request waits on its own thread until it is taken.
        let (requests, incoming) = std::sync::mpsc::sync_channel(0);
        std::thread::scope(|s| {
            s.spawn(move || front.accept(listener, requests));
            for request in incoming {
                self.handle(request);
            }
        });
        Ok(())
    }

    /// Answer a generation request and close its connection. A panic
    /// anywhere (parser or generation) only drops this connection.
    fn handle(&mut self, incoming: Incoming) {
        self.streaming = false;
        // The body's memory is given back once the request is answered.
        let Incoming { stream, request, endpoint, since, body_bytes: _body_bytes } = incoming;
        let respond = AssertUnwindSafe(|| {
            let status = self.respond(endpoint, &request, &stream);
            front::log_request(self.config.log, &request, status, since);
        });
        if catch_unwind(respond).is_err() {
            // The cache may hold a half-processed prompt.
            self.generator.reset();
            // Once a response has started, a second one would corrupt it;
            // closing the connection mid-response tells the client it failed.
            if !self.streaming {
                front::send_failure(&stream, &Failure(500, "server_error", "internal error while generating".into()));
            }
            self.log(format_args!("request failed with an internal error"));
        }
    }

    fn log(&self, line: std::fmt::Arguments<'_>) {
        if self.config.log {
            eprintln!("{line}");
        }
    }

    /// Answer `req` to `endpoint`, returning the status sent.
    fn respond(&mut self, endpoint: Endpoint, req: &Request, out: &TcpStream) -> Status {
        let result = match endpoint {
            Endpoint::Chat => self.chat(req, out),
            Endpoint::Text => self.text(req, out, false),
            Endpoint::Llama => self.text(req, out, true),
        };
        match result {
            Ok(Some(body)) => {
                front::send_json(out, 200, &body);
                200
            }
            Ok(None) => 200,
            Err(f) => {
                // Once a response has started, a failure can only cut it off.
                if !self.streaming {
                    front::send_failure(out, &f);
                }
                f.0
            }
        }
    }

    fn model_card(&self) -> Value {
        json!({
            "id": self.config.model_id, "object": "model", "created": self.started, "owned_by": "trit",
            "meta": {
                "n_ctx": self.generator.context_capacity(),
                "n_vocab": self.generator.model().config().vocab_size,
                "vision": self.generator.vision_config().is_some(),
            },
        })
    }

    fn meta(&mut self, prefix: &str) -> Meta {
        self.requests += 1;
        let created = unix_time();
        Meta { id: format!("{prefix}-{created:x}{:04x}", self.requests), created, model: self.config.model_id.clone() }
    }

    /// `/v1/chat/completions`. `Ok(None)` means the response was streamed.
    fn chat(&mut self, req: &Request, out: &TcpStream) -> Answer {
        let (job, (calls, include_usage)) = self.chat_job(&req.body)?;
        let mut dialect = ChatDialect::new(self.meta("chatcmpl"), self.config.template.splitter(), calls, include_usage);
        self.execute(&job, &mut dialect, out)
    }

    /// The job of a chat request `raw`, how its reply reports tool calls and
    /// whether it asks for usage when streaming.
    fn chat_job(&self, raw: &[u8]) -> std::result::Result<(Job, (CallStyle, bool)), Failure> {
        let body: Value = serde_json::from_slice(raw).map_err(TritError::from)?;
        let params = Params::parse(&body, &self.config.sampling)?;
        let mut chat = ChatRequest::parse(raw, &body)?;
        chat.add_format_instruction();
        let template = &self.config.template;
        let mut stops = params.stop.clone();
        stops.extend(template.stop_strings());
        let spec =
            ReplySpec::new(&chat.tools, &chat.tool_choice, chat.parallel_tool_calls, &chat.response_format, template.reasoning(), stops)?;
        let prefill = spec.as_ref().map(ReplySpec::prefill).unwrap_or_default();
        let prompt = template.render_with_tools(&chat.messages, &chat.rendered_tools()) + &prefill;
        let vision = self.generator.vision_config();
        let images = match vision {
            Some(v) => images::load(&chat.images, &self.config.images, v)?,
            None if chat.images.is_empty() => Vec::new(),
            None => return Err(no_vision().into()),
        };
        let prompt = MultimodalPrompt::from_text(self.tokenizer, &prompt, &images, vision)?;
        let mut job = self.job(prompt.ids, &params, self.generator.context_capacity())?;
        job.images = prompt.images;
        job.cfg.stop_tokens = template.stop_tokens(self.tokenizer);
        job.cfg.checkpoint_before = template.turn_start(self.tokenizer);
        job.stops.extend(template.stop_strings());
        let structured = spec.as_ref().is_some_and(|s| !matches!(s.body, Body::Text));
        job.constraint = spec.map(|spec| {
            let mut c = ReplyConstraint::new(spec);
            c.advance(prefill.as_bytes());
            c
        });
        job.prefill = prefill;
        if structured {
            self.check_room(&job)?;
        }
        Ok((job, (chat.call_style(), params.include_usage)))
    }

    /// Fail when the reply to `job`, which must be a tool call or JSON value,
    /// cannot be completed and ended within its token limit, so that it never
    /// ends cut off.
    fn check_room(&self, job: &Job) -> std::result::Result<(), Failure> {
        let Some(completion) = job.constraint.as_ref().and_then(Constraint::completion) else { return Ok(()) };
        // The shortest completion, then the end-of-turn token.
        let needed = self.tokenizer.encode(&String::from_utf8_lossy(&completion)).len() + 1;
        let room = self.generator.context_capacity() - job.ids.len();
        let what = format!("the reply must be a tool call or JSON value of at least {needed} tokens");
        match job.cfg.max_new_tokens {
            limit if limit < needed => Err(Failure::bad(format!("max_tokens {limit} is too small: {what}"))),
            _ if room < needed => Err(Failure::bad(format!(
                "the prompt leaves room for {room} tokens, but {what}; shorten it or restart the server with a larger --ctx"
            ))),
            _ => Ok(()),
        }
    }

    /// `/v1/completions`, or llama.cpp's `/completion` when `llama`.
    fn text(&mut self, req: &Request, out: &TcpStream, llama: bool) -> Answer {
        let body: Value = serde_json::from_slice(&req.body).map_err(TritError::from)?;
        let params = Params::parse(&body, &self.config.sampling)?;
        let ids = match api::parse_prompt(&body)? {
            Prompt::Text(text) => self.tokenizer.encode_prompt(&text)?,
            Prompt::Tokens(ids) => ids,
        };
        let vocab = self.generator.model().config().vocab_size;
        if ids.is_empty() || ids.iter().any(|&t| t as usize >= vocab) {
            return Err(Failure::bad(format!("prompt token ids must be non-empty and below the vocabulary size {vocab}")));
        }
        let job = self.job(ids, &params, self.config.max_tokens)?;
        if llama {
            self.execute(&job, &mut LlamaDialect, out)
        } else {
            let mut dialect = TextDialect::new(self.meta("cmpl"), params.include_usage);
            self.execute(&job, &mut dialect, out)
        }
    }

    /// Check that `ids` fit the context and build the generation settings.
    fn job(&self, ids: Vec<u32>, params: &Params, default_max: usize) -> std::result::Result<Job, Failure> {
        let capacity = self.generator.context_capacity();
        if ids.len() >= capacity {
            return Err(Failure::bad(format!(
                "the prompt has {} tokens but the context holds {capacity}; shorten it or restart the server with a larger --ctx",
                ids.len()
            )));
        }
        let max = params.max_tokens.unwrap_or(default_max);
        let cfg = GenerationConfig::for_tokenizer(max, params.sampling.clone(), self.tokenizer, false);
        Ok(Job {
            ids,
            cfg,
            stops: params.stop.clone(),
            stream: params.stream,
            prefill: String::new(),
            constraint: None,
            images: Vec::new(),
        })
    }

    /// Generate from the longest cached prefix of `job.ids`, calling `on_text` with new text.
    fn generate(&mut self, job: &Job, on_text: impl FnMut(&str) -> bool) -> Result<Finished> {
        let t0 = Instant::now();
        let resumed = self.cache.resume(&mut self.generator, &job.ids, &job.images);
        let (cached, resume_secs) = (resumed.tokens, t0.elapsed().as_secs_f64());
        let mut constraint = job.constraint.clone();
        let constraint = constraint.as_mut().map(|c| c as &mut dyn Constraint);
        let out = self.generator.generate_text_guided(self.tokenizer, &job.ids[cached..], &job.cfg, &job.stops, constraint, on_text)?;
        let g = out.generation;
        self.log(format_args!(
            "prompt {} tokens, {cached} cached ({:?}, restored in {resume_secs:.2}s), {:.2}s prefill; {} generated; {} contexts saved in memory ({})",
            job.ids.len(),
            resumed.hit,
            g.stats.prefill_secs,
            g.tokens.len(),
            self.cache.len(),
            format_bytes(self.cache.ram_bytes()),
        ));
        self.cache.finish(&self.generator);
        Ok(Finished {
            text: format!("{}{}", job.prefill, out.text),
            finish: api::finish_reason(g.stop),
            prompt_tokens: job.ids.len(),
            cached_tokens: cached,
            completion_tokens: g.tokens.len(),
            stats: g.stats,
        })
    }

    /// Run `job` and answer in `dialect`: a JSON body, or an event stream
    /// written to `out` (then `Ok(None)`).
    fn execute(&mut self, job: &Job, dialect: &mut dyn Dialect, out: &TcpStream) -> Answer {
        if !job.stream {
            return self.execute_whole(job, dialect, out);
        }
        let Ok(mut events) = EventStream::start(out) else { return Ok(None) };
        self.streaming = true;
        let send_all = |events: &mut EventStream<&TcpStream>, values: Vec<Value>| values.iter().all(|v| events.send(&v.to_string()));
        if send_all(&mut events, dialect.head()) && send_all(&mut events, dialect.delta(&job.prefill)) {
            // Stop generating as soon as the client is gone.
            match self.generate(job, |piece| send_all(&mut events, dialect.delta(piece))) {
                Ok(done) => {
                    send_all(&mut events, dialect.tail(&done));
                }
                Err(e) => {
                    let f = Failure::from(e);
                    events.send(&api::error_body(&f.2, f.1).to_string());
                }
            }
        }
        if dialect.done_marker() {
            events.send("[DONE]");
        }
        events.finish();
        Ok(None)
    }

    /// Run `job` for a client that waits for the whole reply, and stop once
    /// it is gone (the request is fully read, so nobody waits any more). A
    /// client that only shut down its sending side may still be reading: the
    /// response is then started at once, in chunked encoding, and a closed
    /// socket answers that with a reset, which the next check sees.
    fn execute_whole(&mut self, job: &Job, dialect: &mut dyn Dialect, out: &TcpStream) -> Answer {
        let (mut pieces, mut started) = (0usize, None);
        let result = catch_unwind(AssertUnwindSafe(|| {
            self.generate(job, |_| {
                pieces += 1;
                if !pieces.is_multiple_of(PEER_CHECK_INTERVAL) {
                    return true;
                }
                match front::peer(out) {
                    front::Peer::Open => true,
                    front::Peer::HalfClosed => {
                        let response = started.get_or_insert_with(|| ChunkedResponse::start(out, "application/json"));
                        response.as_ref().is_ok_and(ChunkedResponse::is_open)
                    }
                    front::Peer::Gone => false,
                }
            })
        }));
        // Known before a panic is passed on: a started response gets no second one.
        self.streaming = started.is_some();
        let body = dialect.body(&result.unwrap_or_else(|panic| resume_unwind(panic))?);
        let Some(started) = started else { return Ok(Some(body)) };
        if let Ok(mut response) = started {
            response.send(body.to_string().as_bytes());
            response.finish();
        }
        Ok(None)
    }
}

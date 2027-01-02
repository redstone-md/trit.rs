//! OpenAI-compatible HTTP completion server.
//!
//! Endpoints (the `/v1` prefix is optional):
//! * `GET  /health`
//! * `GET  /v1/models`, `GET /v1/models/{id}`
//! * `POST /v1/chat/completions` — OpenAI chat, streamed or not, with tool
//!   calling (`tools`, `tool_choice`, `parallel_tool_calls`) and JSON
//!   replies (`response_format`), both enforced by constrained decoding
//!   ([`crate::inference::tools`])
//! * `POST /v1/responses` — OpenAI responses: the same as items and named
//!   events; the latest are kept in memory for requests that refer to them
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
mod choices;
mod client;
mod failure;
mod front;
pub mod http;
pub mod images;

use std::net::TcpListener;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use self::api::{
    CallStyle, ChatDialect, ChatRequest, Dialect, Endpoint, KeptResponses, LlamaDialect, Meta, Params, Prompt, ResponsesDialect,
    ResponsesRequest, TextDialect,
};
use self::choices::Choices;
use self::client::Client;
use self::failure::{Failure, Status};
use self::front::{Front, Incoming};
use self::http::Request;
use self::images::ImageLimits;
use crate::inference::guide::Spelling;
use crate::inference::tools::{Body, CallGrammar, ReplyConstraint, ReplySpec};
use crate::inference::{
    no_vision, ChatTemplate, Constraint, GenerationConfig, Generator, ImageSpan, MultimodalPrompt, PromptCache, PromptCacheConfig,
    ReplyStart, SamplingConfig,
};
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
    /// Most bytes the caches of a request's choices sampled together may
    /// take (`None`: the memory available once the request's prompt was
    /// resumed from the prompt cache), whatever memory is available.
    pub choices_ram: Option<u64>,
    /// A client gets something at least this often once its reply was
    /// started, if only a comment or white space, so that neither it nor a
    /// proxy gives the connection up while a long prompt is processed.
    pub heartbeat: Duration,
    /// A reply that is not streamed is started this long after the client
    /// connected, even if its content is not known yet.
    pub reply_start: Duration,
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
            choices_ram: None,
            heartbeat: Duration::from_secs(10),
            reply_start: Duration::from_secs(60),
        }
    }
}

/// Outcome of an endpoint: a JSON body to send, `None` once the whole
/// response was written, or a failure.
type Answer = std::result::Result<Option<Value>, Failure>;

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
    /// Responses that requests to `/v1/responses` may refer to.
    kept: Arc<Mutex<KeptResponses>>,
}

/// A tokenized request ready to run.
struct Job {
    ids: Vec<u32>,
    cfg: GenerationConfig,
    /// Choices to generate (see [`Params::n`]).
    n: usize,
    stops: Vec<String>,
    stream: bool,
    /// Start of the reply that ends the prompt; reported as generated text.
    prefill: String,
    /// What the generated tokens must satisfy (after the prefill).
    constraint: Option<ReplyConstraint>,
    /// Images filling pad tokens of `ids`.
    images: Vec<ImageSpan>,
}

/// How the replies to a chat request are read and reported.
struct ReplyForm {
    start: ReplyStart,
    calls: CallStyle,
    /// How the calls allowed are written.
    grammar: Option<CallGrammar>,
    include_usage: bool,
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
        Ok(Self { generator, cache, tokenizer, config, started: unix_time(), requests: 0, kept: Arc::default() })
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
        let (mut job, _) = self.chat_job(body).map_err(|f| TritError::config(f.message))?;
        (job.cfg.max_new_tokens, job.n) = (0, 1);
        let prepared = self.prepare(&job)?;
        let done = self.generate(&job, &prepared, |_, _, _| true)?;
        self.cache.flush();
        Ok((done[0].prompt_tokens, done[0].cached_tokens))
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
        // The body's memory is given back once the request is answered.
        let Incoming { stream, request, endpoint, since, body_bytes: _body_bytes } = incoming;
        let client = match Client::new(stream, since, !request.http10, &self.config) {
            Ok(client) => client,
            Err(e) => return self.log(format_args!("connection dropped: {e}")),
        };
        let respond = AssertUnwindSafe(|| {
            let status = self.respond(endpoint, &request, &client);
            front::log_request(self.config.log, &request, status, since);
        });
        if catch_unwind(respond).is_err() {
            // The cache may hold a half-processed prompt, the hook the connection.
            self.generator.reset();
            self.generator.take_prefill_hook();
            // Once a response has started, a second one would corrupt it;
            // closing the connection mid-response tells the client it failed.
            if !client.started() {
                client.answer(|out| {
                    front::send_failure(out, &Failure::new(500, "server_error", "internal error while generating"));
                });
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
    fn respond(&mut self, endpoint: Endpoint, req: &Request, client: &Client) -> Status {
        let result = match endpoint {
            Endpoint::Chat => self.chat(req, client),
            Endpoint::Responses => self.responses(req, client),
            text => self.text(req, client, text),
        };
        match result {
            Ok(Some(body)) => client.answer(|out| front::send_json(out, 200, &body)),
            Ok(None) => {}
            Err(f) => {
                // A response that has started holds its failure already.
                if !f.is_cancelled() && !client.started() {
                    client.answer(|out| front::send_failure(out, &f));
                }
                return f.status;
            }
        }
        200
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
    fn chat(&mut self, req: &Request, out: &Client) -> Answer {
        let (job, form) = self.chat_job(&req.body)?;
        let meta = self.meta("chatcmpl");
        let dialect = |i| {
            let dialect = ChatDialect::new(meta.clone(), form.start.splitter(), form.calls, form.include_usage);
            dialect.with_calls(form.grammar.as_ref()).with_index(i)
        };
        let choices = (0..job.n).map(|i| Box::new(dialect(i)) as Box<dyn Dialect>).collect();
        self.execute(&job, Choices::new(choices), out)
    }

    /// `/v1/responses`, as the chat completion it amounts to.
    fn responses(&mut self, req: &Request, out: &Client) -> Answer {
        let request = ResponsesRequest::parse(&req.body, &self.kept.lock().unwrap_or_else(PoisonError::into_inner))?;
        let (job, form) = self.chat_job(&request.chat)?;
        let (model, tools) = ((self.config.model_id.as_str(), unix_time()), form.calls != CallStyle::None);
        let dialect = ResponsesDialect::new(request, model, form.start.splitter(), tools, form.grammar.as_ref(), &self.kept);
        self.execute(&job, Choices::new(vec![Box::new(dialect)]), out)
    }

    /// The job of a chat request `raw`, and how its replies are read.
    fn chat_job(&self, raw: &[u8]) -> std::result::Result<(Job, ReplyForm), Failure> {
        let body: Value = serde_json::from_slice(raw).map_err(TritError::from)?;
        let params = Params::parse(&body, &self.config.sampling, Endpoint::Chat)?;
        let mut chat = ChatRequest::parse(raw, &body)?;
        chat.add_format_instruction();
        let template = &self.config.template;
        let start = template.start(self.tokenizer, chat.thinking);
        let mut stops = params.stop.clone();
        stops.extend(template.stop_strings());
        let spec = ReplySpec::new(
            &chat.tools,
            &chat.tool_choice,
            chat.parallel_tool_calls,
            &chat.response_format,
            template.call_format(),
            start.reasoning(),
            stops,
        )?;
        let prefill = spec.as_ref().map(ReplySpec::prefill).unwrap_or_default();
        let prompt = template.render_from(&chat.messages, &chat.rendered_tools(), start) + &prefill;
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
        let grammar = spec.as_ref().and_then(|s| s.calls.clone());
        let structured = spec.as_ref().is_some_and(|s| !matches!(s.body, Body::Text));
        job.constraint = spec.map(|spec| {
            let mut c = ReplyConstraint::new(spec);
            c.advance_prefill(&prefill);
            // Once for all choices, which copy it.
            c.fill_with(Spelling::new(&job.cfg.sampling).filler(self.tokenizer));
            c
        });
        job.prefill = prefill;
        if structured {
            self.check_room(&job)?;
        }
        Ok((job, ReplyForm { start, calls: chat.call_style(), grammar, include_usage: params.include_usage }))
    }

    /// Fail when the reply to `job`, which must be a tool call or JSON value,
    /// cannot be completed and ended within its token limit, so that it never
    /// ends cut off.
    fn check_room(&self, job: &Job) -> std::result::Result<(), Failure> {
        let spelling = Spelling::new(&job.cfg.sampling);
        let Some(completion) = job.constraint.as_ref().and_then(Constraint::completion) else { return Ok(()) };
        // The shortest completion, then the end-of-turn token. Bans may leave
        // no way to write that one: another may do, but none in less room.
        let count = |spelling: &Spelling| spelling.whole(self.tokenizer, &completion);
        let Some(tokens) = count(&spelling).or_else(|| count(&Spelling::new(&SamplingConfig::DEFAULT))) else { return Ok(()) };
        let needed = tokens + 1;
        let room = self.generator.context_capacity() - job.ids.len();
        let what = format!("the reply must be a tool call or JSON value of at least {needed} tokens");
        match job.cfg.max_new_tokens {
            limit if limit < needed => Err(Failure::bad(format!("max_tokens {limit} is too small: {what}"))),
            _ if room < needed => {
                let why = format!(", which leaves room for {room}, and {what}");
                Err(Failure::too_long(job.ids.len(), self.generator.context_capacity(), &why))
            }
            _ => Ok(()),
        }
    }

    /// `/v1/completions` or llama.cpp's `/completion` (`endpoint`).
    fn text(&mut self, req: &Request, out: &Client, endpoint: Endpoint) -> Answer {
        let body: Value = serde_json::from_slice(&req.body).map_err(TritError::from)?;
        let params = Params::parse(&body, &self.config.sampling, endpoint)?;
        let ids = match api::parse_prompt(&body)? {
            Prompt::Text(text) => self.tokenizer.encode_prompt(&text)?,
            Prompt::Tokens(ids) => ids,
        };
        let vocab = self.generator.model().config().vocab_size;
        if ids.is_empty() || ids.iter().any(|&t| t as usize >= vocab) {
            return Err(Failure::bad(format!("prompt token ids must be non-empty and below the vocabulary size {vocab}")));
        }
        let job = self.job(ids, &params, self.config.max_tokens)?;
        if endpoint == Endpoint::Llama {
            if job.n > 1 {
                return Err(Failure::bad("/completion answers with one choice; use /v1/completions for several ('n')"));
            }
            self.execute(&job, Choices::new(vec![Box::new(LlamaDialect)]), out)
        } else {
            let meta = self.meta("cmpl");
            let dialect = |i| TextDialect::new(meta.clone(), params.include_usage).with_index(i);
            self.execute(&job, Choices::new((0..job.n).map(|i| Box::new(dialect(i)) as Box<dyn Dialect>).collect()), out)
        }
    }

    /// Check that `ids` fit the context and build the generation settings.
    fn job(&self, ids: Vec<u32>, params: &Params, default_max: usize) -> std::result::Result<Job, Failure> {
        let capacity = self.generator.context_capacity();
        if ids.len() >= capacity {
            return Err(Failure::too_long(ids.len(), capacity, ", reply included"));
        }
        let max = params.max_tokens.unwrap_or(default_max);
        let cfg = GenerationConfig {
            logprobs: params.logprobs,
            ..GenerationConfig::for_tokenizer(max, params.sampling.clone(), self.tokenizer, false)
        };
        Ok(Job {
            ids,
            cfg,
            n: params.n,
            stops: params.stop.clone(),
            stream: params.stream,
            prefill: String::new(),
            constraint: None,
            images: Vec::new(),
        })
    }
}

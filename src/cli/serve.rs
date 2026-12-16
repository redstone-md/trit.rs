//! `trit serve`: OpenAI-compatible HTTP server (see [`trit::inference::server`]).

use std::net::TcpListener;
use std::path::PathBuf;
use std::time::Instant;

use clap::Args;

use super::common::{chat_context, describe, describe_speculation, CacheArgs, ModelArgs, SamplingArgs, SpeculationArgs};
use super::images::ServerImageArgs;
use super::parse::positive;
use super::template::TemplateArgs;
use trit::inference::server::{Server, ServerConfig};
use trit::inference::{DiskConfig, Generator, PromptCacheConfig};
use trit::memory::{format_bytes, parse_bytes};
use trit::models::KvCache;
use trit::storage::read_file;
use trit::{Result, TritError};

/// Prompt caching flags.
#[derive(Args)]
pub struct PromptCacheArgs {
    /// Conversations kept in memory besides the current one, so that
    /// interleaved requests (an agent's title or summary requests,
    /// sub-agents, another chat) do not evict each other's cache (0: none).
    #[arg(long, default_value_t = PromptCacheConfig::DEFAULT_SLOTS)]
    pub cache_slots: usize,
    /// Memory for them, e.g. 2G or 512M (default: an eighth of the RAM).
    #[arg(long, value_parser = parse_bytes)]
    pub cache_ram: Option<u64>,
    /// Directory where long prompts' caches are saved, to be reused after a
    /// restart (one subdirectory per model).
    #[arg(long)]
    pub cache_dir: Option<PathBuf>,
    /// Disk space for --cache-dir, e.g. 20G (least recently used files go first).
    #[arg(long, value_parser = parse_bytes, default_value = "8G")]
    pub cache_disk: u64,
    /// Shortest prompt saved to --cache-dir; a conversation is saved again
    /// once it grew by as many tokens.
    #[arg(long, default_value_t = DiskConfig::DEFAULT_MIN_TOKENS)]
    pub cache_min_tokens: usize,
    /// A chat request (the JSON body of /v1/chat/completions, e.g. an
    /// agent's system prompt and tools) whose prompt is processed at
    /// startup, so that the first request starting with it is fast.
    #[arg(long)]
    pub cache_warm: Option<PathBuf>,
    /// Message boundaries per conversation that hybrid (Gated DeltaNet)
    /// models can resume from: the end of the system prompt and the latest
    /// turns (each a copy of the recurrent state, counted in the memory
    /// check at startup).
    #[arg(long, default_value_t = KvCache::DEFAULT_CHECKPOINTS)]
    pub checkpoints: usize,
}

impl PromptCacheArgs {
    pub fn config(&self) -> PromptCacheConfig {
        PromptCacheConfig {
            slots: self.cache_slots,
            ram_bytes: self.cache_ram.unwrap_or_else(PromptCacheConfig::default_ram_bytes),
            disk: self.cache_dir.clone().map(|dir| DiskConfig { dir, max_bytes: self.cache_disk, min_tokens: self.cache_min_tokens }),
        }
    }
}

#[derive(Args)]
pub struct ServeArgs {
    #[command(flatten)]
    pub model: ModelArgs,
    #[command(flatten)]
    pub sampling: SamplingArgs,
    #[command(flatten)]
    pub cache: CacheArgs,
    #[command(flatten)]
    pub template: TemplateArgs,
    #[command(flatten)]
    pub speculation: SpeculationArgs,
    /// Address to listen on (0.0.0.0 exposes the server on the LAN).
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    #[arg(long, default_value_t = 8080)]
    pub port: u16,
    /// Tokens to generate for text completions that set no limit (chat
    /// completions run to the end of the reply, bounded by the context).
    #[arg(short = 'n', long = "n-predict", default_value_t = 128)]
    pub n_predict: usize,
    /// Context size shared by all requests (default: the model's maximum, at most 8192).
    #[arg(short = 'c', long, value_parser = positive)]
    pub ctx: Option<usize>,
    /// Require `Authorization: Bearer <KEY>` on every request but /health
    /// (default: any key, or none, is accepted).
    #[arg(long)]
    pub api_key: Option<String>,
    #[command(flatten)]
    pub images: ServerImageArgs,
    #[command(flatten)]
    pub prompt_cache: PromptCacheArgs,
}

/// Binds the server's address, naming it if that fails.
fn listen(host: &str, port: u16) -> Result<TcpListener> {
    TcpListener::bind((host, port)).map_err(|e| TritError::config(format!("cannot listen on {host}:{port}: {e}")))
}

/// Checks that the address can be listened on without holding it, so that
/// connections are refused until the server can answer them rather than left
/// waiting in the backlog while the model loads.
pub(super) fn check_address(host: &str, port: u16) -> Result<()> {
    listen(host, port).map(drop)
}

pub fn serve(a: ServeArgs) -> Result<()> {
    let sampling = a.sampling.config()?;
    // The address and the warm-up request are checked before the slow model load.
    check_address(&a.host, a.port)?;
    let warm = a.prompt_cache.cache_warm.as_deref().map(|p| read_file(p).map(|body| (p, body))).transpose()?;
    let (model, tok, draft) = a.speculation.load_with(&a.model)?;
    let template = a.template.resolve(&tok);
    let context = chat_context(a.ctx, &model, &template, &tok, "")?;
    let mut generator = Generator::with_checkpoints(&model, context, a.cache.cache_type, a.prompt_cache.checkpoints)?;
    a.speculation.attach(&mut generator, draft.as_ref(), a.cache.cache_type)?;
    let name = a.model.model.file_stem().map_or_else(|| "trit".to_string(), |s| s.to_string_lossy().into_owned());
    let config = ServerConfig {
        sampling,
        max_tokens: a.n_predict,
        api_key: a.api_key.clone(),
        log: true,
        images: a.images.limits(),
        cache: a.prompt_cache.config(),
        ..ServerConfig::new(name, template)
    };
    eprintln!(
        "model: {}\ncontext: {} tokens (KV cache {}), chat template: {:?}",
        describe(&model),
        generator.context_capacity(),
        format_bytes(generator.cache_bytes() as u64),
        config.template,
    );
    if let Some(line) = describe_speculation(&generator) {
        eprintln!("{line}");
    }
    let mut server = Server::new(generator, &tok, config)?;
    eprintln!("{}", server.prompt_cache().describe());
    if let Some((path, body)) = &warm {
        let t0 = Instant::now();
        let (tokens, cached) = server.warm(body).map_err(|e| e.at(path))?;
        eprintln!("warmed {}: {tokens} tokens ({cached} cached) in {:.1}s", path.display(), t0.elapsed().as_secs_f64());
    }
    // Listened on and announced once everything else at startup has succeeded.
    let listener = listen(&a.host, a.port)?;
    eprintln!("OpenAI API at http://{}/v1", listener.local_addr()?);
    server.run(&listener)
}

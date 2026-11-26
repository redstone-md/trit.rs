//! `trit serve`: OpenAI-compatible HTTP server (see [`trit::inference::server`]).

use std::net::TcpListener;

use clap::Args;

use super::common::{chat_context, describe, describe_speculation, CacheArgs, ModelArgs, SamplingArgs, SpeculationArgs, TemplateArgs};
use super::images::ServerImageArgs;
use trit::inference::server::{Server, ServerConfig};
use trit::memory::format_bytes;
use trit::Result;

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
    #[arg(short = 'c', long)]
    pub ctx: Option<usize>,
    /// Require `Authorization: Bearer <KEY>` on every request but /health
    /// (default: any key, or none, is accepted).
    #[arg(long)]
    pub api_key: Option<String>,
    #[command(flatten)]
    pub images: ServerImageArgs,
}

pub fn serve(a: ServeArgs) -> Result<()> {
    let (model, tok) = a.model.load_for_inference()?;
    let template = a.template.resolve(&tok);
    let draft = a.speculation.load_draft(Some(&tok))?;
    let mut generator = a.cache.generator(&model, chat_context(a.ctx, &model))?;
    a.speculation.attach(&mut generator, draft.as_ref(), a.cache.cache_type)?;
    let name = a.model.model.file_stem().map_or_else(|| "trit".to_string(), |s| s.to_string_lossy().into_owned());
    let config = ServerConfig {
        sampling: a.sampling.config(),
        max_tokens: a.n_predict,
        api_key: a.api_key.clone(),
        log: true,
        images: a.images.limits(),
        ..ServerConfig::new(name, template)
    };
    let listener = TcpListener::bind((a.host.as_str(), a.port))?;
    eprintln!(
        "model: {}\ncontext: {} tokens (KV cache {}), chat template: {:?}\nOpenAI API at http://{}/v1",
        describe(&model),
        generator.context_capacity(),
        format_bytes(generator.cache_bytes() as u64),
        config.template,
        listener.local_addr()?,
    );
    if let Some(line) = describe_speculation(&generator) {
        eprintln!("{line}");
    }
    Server::new(generator, &tok, config).run(&listener)
}

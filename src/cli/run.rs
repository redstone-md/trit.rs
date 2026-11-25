//! `trit generate`, `trit chat` and `trit perplexity`.

use std::io::{BufRead, Write};
use std::path::PathBuf;

use clap::Args;

use super::common::{describe, print_stats, CacheArgs, ModelArgs, SamplingArgs};
use trit::data::{DataLoader, TokenDataset};
use trit::inference::{ChatTemplate, Generation, GenerationConfig, Generator, StopReason};
use trit::models::Transformer;
use trit::tokenizer::{AnyTokenizer, Tokenizer};
use trit::{bail, Result, TritError};

#[derive(Args)]
pub struct GenerateArgs {
    #[command(flatten)]
    pub model: ModelArgs,
    #[command(flatten)]
    pub sampling: SamplingArgs,
    #[command(flatten)]
    pub cache: CacheArgs,
    /// Prompt text.
    #[arg(short, long, default_value = "")]
    pub prompt: String,
    /// Read the prompt from a file.
    #[arg(short = 'f', long)]
    pub file: Option<PathBuf>,
    /// Tokens to generate.
    #[arg(short = 'n', long = "n-predict", default_value_t = 128)]
    pub n_predict: usize,
    /// Context size (default: the model's maximum).
    #[arg(short = 'c', long)]
    pub ctx: Option<usize>,
    /// Keep generating after the end-of-text token.
    #[arg(long)]
    pub ignore_eos: bool,
    /// Print model information before generating.
    #[arg(short, long)]
    pub verbose: bool,
}

pub fn generate(a: GenerateArgs) -> Result<()> {
    let (model, tok) = a.model.load_for_inference()?;
    if a.verbose {
        eprintln!("model: {}", describe(&model));
    }
    let prompt = match &a.file {
        Some(f) => std::fs::read_to_string(f)?,
        None => a.prompt.clone(),
    };
    let ids = tok.encode_prompt(&prompt)?;
    let cfg = GenerationConfig::for_tokenizer(a.n_predict, a.sampling.config(), &tok, a.ignore_eos);
    let mut gen = a.cache.generator(&model, cfg.context_for(ids.len(), a.ctx.unwrap_or(model.config().max_seq_len))?)?;

    print!("{prompt}");
    let out = stream(&mut gen, &tok, &ids, &cfg, &[])?;
    println!();
    print_stats(&out.stats);
    Ok(())
}

/// Generate while printing decoded text to stdout as it arrives; generation
/// ends at any of `stops`, which are never printed.
fn stream(gen: &mut Generator<'_>, tok: &AnyTokenizer, prompt: &[u32], cfg: &GenerationConfig, stops: &[String]) -> Result<Generation> {
    let out = gen.generate_text(tok, prompt, cfg, stops, |piece| {
        let mut stdout = std::io::stdout().lock();
        let _ = write!(stdout, "{piece}");
        let _ = stdout.flush();
    })?;
    Ok(out.generation)
}

/// Context of `trit chat` unless `--ctx` is given: imported models allow 32k
/// tokens, whose KV cache alone would not fit small boards.
const DEFAULT_CHAT_CONTEXT: usize = 8192;

#[derive(Args)]
pub struct ChatArgs {
    #[command(flatten)]
    pub model: ModelArgs,
    #[command(flatten)]
    pub sampling: SamplingArgs,
    #[command(flatten)]
    pub cache: CacheArgs,
    /// Maximum tokens per reply.
    #[arg(short = 'n', long = "n-predict", default_value_t = 256)]
    pub n_predict: usize,
    /// Context size (default: the model's maximum, at most 8192).
    #[arg(short = 'c', long)]
    pub ctx: Option<usize>,
    /// Text placed before the conversation.
    #[arg(long, default_value = "")]
    pub system: String,
    #[arg(long, default_value = "User: ")]
    pub user_prefix: String,
    #[arg(long, default_value = "Assistant:")]
    pub assistant_prefix: String,
    /// Prompt layout: ChatML when the tokenizer has its markers, else the
    /// plain user/assistant prefixes.
    #[arg(long, value_enum, default_value_t = TemplateArg::Auto)]
    pub template: TemplateArg,
    /// Skip Qwen3-style reasoning (pre-fill an empty `<think>` block).
    #[arg(long)]
    pub no_think: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum TemplateArg {
    Auto,
    Plain,
    Chatml,
}

pub fn chat(a: ChatArgs) -> Result<()> {
    let (model, tok) = a.model.load_for_inference()?;
    let mut gen = a.cache.generator(&model, a.ctx.unwrap_or(model.config().max_seq_len.min(DEFAULT_CHAT_CONTEXT)))?;
    let plain = ChatTemplate::Plain { user: a.user_prefix.clone(), assistant: a.assistant_prefix.clone() };
    let template = match a.template {
        TemplateArg::Auto => ChatTemplate::detect(&tok, !a.no_think, plain),
        TemplateArg::Plain => plain,
        TemplateArg::Chatml => ChatTemplate::ChatMl { think: !a.no_think },
    };
    let mut cfg = GenerationConfig::for_tokenizer(a.n_predict, a.sampling.config(), &tok, false);
    cfg.stop_tokens = template.stop_tokens(&tok);
    let stops = template.stop_strings();
    eprintln!("model: {}\ncontext: {} tokens. Commands: /reset, /exit", describe(&model), gen.context_capacity());
    let (mut first, mut after_reply) = (true, false);
    let stdin = std::io::stdin();
    loop {
        print!("\n> ");
        std::io::stdout().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim();
        match line {
            "/exit" | "/quit" => break,
            "/reset" => {
                gen.reset();
                (first, after_reply) = (true, false);
                eprintln!("(context cleared)");
                continue;
            }
            "" => continue,
            _ => {}
        }
        let mut ids = tok.encode(&template.turn(&a.system, first, after_reply, line));
        if ids.len() + 1 > gen.context_capacity() - gen.history().len() {
            eprintln!("(context full — resetting)");
            gen.reset();
            ids = tok.encode(&template.turn(&a.system, true, false, line));
        }
        first = false;
        let out = stream(&mut gen, &tok, &ids, &cfg, &stops)?;
        // Every reply that was not cut by a full context still needs its end-of-turn marker.
        after_reply = out.stop != StopReason::ContextFull;
        print_stats(&out.stats);
    }
    Ok(())
}

#[derive(Args)]
pub struct PerplexityArgs {
    #[command(flatten)]
    pub model: ModelArgs,
    /// Token stream produced by `trit tokenize`.
    #[arg(short, long, conflicts_with = "text")]
    pub data: Option<PathBuf>,
    /// Plain text file (encoded with the model's tokenizer).
    #[arg(long)]
    pub text: Option<PathBuf>,
    #[arg(long, default_value_t = 256)]
    pub seq_len: usize,
    #[arg(short, long, default_value_t = 4)]
    pub batch_size: usize,
    /// Upper bound on evaluated batches.
    #[arg(long, default_value_t = 64)]
    pub max_batches: usize,
}

pub fn perplexity(a: PerplexityArgs) -> Result<()> {
    let (loaded, tok) = a.model.load(&Default::default())?;
    let model: Transformer = loaded.model;
    let seq = a.seq_len.min(model.config().max_seq_len);
    let dataset = match (&a.data, &a.text) {
        (Some(d), _) => TokenDataset::open(d, seq)?,
        (None, Some(t)) => {
            let tok = tok.ok_or_else(|| TritError::config("--text needs a tokenizer"))?;
            TokenDataset::from_tokens(tok.encode(&std::fs::read_to_string(t)?), seq)
        }
        (None, None) => bail!(Config, "pass --data or --text"),
    };
    let mut loader = DataLoader::new(dataset, a.batch_size).drop_last(false);
    let stats = trit::train::evaluate(&model, &mut loader, a.max_batches, 0);
    println!(
        "tokens: {} | loss: {:.4} | perplexity: {:.3} | {:.0} tok/s",
        stats.tokens,
        stats.loss,
        stats.perplexity(),
        stats.tokens_per_sec()
    );
    Ok(())
}

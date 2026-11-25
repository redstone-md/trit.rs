//! `trit generate`, `trit chat` and `trit perplexity`.

use std::io::{BufRead, Write};
use std::path::PathBuf;

use clap::Args;

use super::common::{describe, print_stats, CacheArgs, ModelArgs, SamplingArgs};
use trit::data::{DataLoader, TokenDataset};
use trit::inference::{Generation, GenerationConfig, Generator};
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
    #[arg(short = 'c', long)]
    pub ctx: Option<usize>,
    /// Text placed before the conversation.
    #[arg(long, default_value = "")]
    pub system: String,
    #[arg(long, default_value = "User: ")]
    pub user_prefix: String,
    #[arg(long, default_value = "Assistant:")]
    pub assistant_prefix: String,
}

pub fn chat(a: ChatArgs) -> Result<()> {
    let (model, tok) = a.model.load_for_inference()?;
    let mut gen = a.cache.generator(&model, a.ctx.unwrap_or(model.config().max_seq_len))?;
    let cfg = GenerationConfig::for_tokenizer(a.n_predict, a.sampling.config(), &tok, false);
    let stops = [format!("\n{}", a.user_prefix.trim_end())];
    eprintln!("model: {}\ncontext: {} tokens. Commands: /reset, /exit", describe(&model), gen.context_capacity());
    let mut first = true;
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
                first = true;
                eprintln!("(context cleared)");
                continue;
            }
            "" => continue,
            _ => {}
        }
        let mut turn = String::new();
        if first && !a.system.is_empty() {
            turn.push_str(&a.system);
            turn.push('\n');
        }
        turn.push_str(&format!("{}{line}\n{}", a.user_prefix, a.assistant_prefix));
        let ids = tok.encode(&turn);
        if ids.len() + 1 > gen.context_capacity() - gen.history().len() {
            eprintln!("(context full — resetting)");
            gen.reset();
        }
        first = false;
        let out = stream(&mut gen, &tok, &ids, &cfg, &stops)?;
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

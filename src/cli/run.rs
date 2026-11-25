//! `trit generate`, `trit chat` and `trit perplexity`.

use std::io::{BufRead, Write};
use std::path::PathBuf;

use clap::Args;

use super::common::{describe, ModelArgs, SamplingArgs};
use trit::data::{DataLoader, TokenDataset};
use trit::inference::{Generation, GenerationConfig, GenerationStats, Generator};
use trit::models::Transformer;
use trit::tokenizer::{AnyTokenizer, StreamDecoder, Tokenizer};
use trit::{Result, TritError};

#[derive(Args)]
pub struct GenerateArgs {
    #[command(flatten)]
    pub model: ModelArgs,
    #[command(flatten)]
    pub sampling: SamplingArgs,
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

fn generation_config(n: usize, sampling: &SamplingArgs, tok: &AnyTokenizer, ignore_eos: bool) -> GenerationConfig {
    GenerationConfig {
        max_new_tokens: n,
        sampling: sampling.config(),
        eos_id: if ignore_eos { None } else { tok.eos_id() },
        stop_tokens: Vec::new(),
    }
}

fn print_stats(s: &GenerationStats) {
    eprintln!(
        "\nprompt eval: {:>5} tokens in {:>8.1} ms ({:>8.2} tok/s)\n       eval: {:>5} tokens in {:>8.1} ms ({:>8.2} tok/s)",
        s.prompt_tokens,
        s.prefill_secs * 1e3,
        s.prefill_tokens_per_sec(),
        s.generated_tokens,
        s.decode_secs * 1e3,
        s.decode_tokens_per_sec()
    );
}

/// Encode a prompt, starting from end-of-text when it is empty.
fn encode_prompt(tok: &AnyTokenizer, text: &str) -> Result<Vec<u32>> {
    let ids = tok.encode(text);
    if !ids.is_empty() {
        return Ok(ids);
    }
    tok.eos_id().map(|e| vec![e]).ok_or_else(|| TritError::config("empty prompt and the tokenizer has no end-of-text token"))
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
    let ids = encode_prompt(&tok, &prompt)?;
    let ctx = a.ctx.unwrap_or(model.config().max_seq_len);
    let mut gen = Generator::new(&model, ctx.min(ids.len() + a.n_predict))?;
    let cfg = generation_config(a.n_predict, &a.sampling, &tok, a.ignore_eos);

    print!("{prompt}");
    let out = stream(&mut gen, &tok, &ids, &cfg, None)?;
    println!();
    print_stats(&out.stats);
    Ok(())
}

/// Generate while printing decoded text as it arrives. Generation ends early
/// when `stop` appears; text that could be the beginning of `stop` is held back
/// so the stop sequence itself is never printed.
fn stream(gen: &mut Generator<'_>, tok: &AnyTokenizer, prompt: &[u32], cfg: &GenerationConfig, stop: Option<&str>) -> Result<Generation> {
    let mut decoder = StreamDecoder::new();
    let mut text = String::new();
    let mut printed = 0;
    let hold = stop.map_or(0, str::len);
    let emit = |upto: usize, printed: &mut usize, text: &str| {
        if upto > *printed {
            let mut out = std::io::stdout().lock();
            let _ = write!(out, "{}", &text[*printed..upto]);
            let _ = out.flush();
            *printed = upto;
        }
    };
    let out = gen.generate(prompt, cfg, |t| {
        text.push_str(&decoder.push(&tok.decode_bytes(&[t])));
        if let Some(pos) = stop.and_then(|s| text.find(s)) {
            text.truncate(pos);
            return false;
        }
        let mut safe = text.len().saturating_sub(hold);
        while !text.is_char_boundary(safe) {
            safe -= 1;
        }
        emit(safe, &mut printed, &text);
        true
    })?;
    text.push_str(&decoder.finish());
    if let Some(pos) = stop.and_then(|s| text.find(s)) {
        text.truncate(pos);
    }
    emit(text.len(), &mut printed, &text);
    Ok(out)
}

#[derive(Args)]
pub struct ChatArgs {
    #[command(flatten)]
    pub model: ModelArgs,
    #[command(flatten)]
    pub sampling: SamplingArgs,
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
    let mut gen = Generator::new(&model, a.ctx.unwrap_or(model.config().max_seq_len))?;
    let cfg = generation_config(a.n_predict, &a.sampling, &tok, false);
    let stop = format!("\n{}", a.user_prefix.trim_end());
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
        let out = stream(&mut gen, &tok, &ids, &cfg, Some(&stop))?;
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
        (None, None) => return Err(TritError::config("pass --data or --text")),
    };
    let mut loader = DataLoader::new(dataset, a.batch_size).drop_last(false);
    let t0 = std::time::Instant::now();
    let stats = trit::train::evaluate(&model, &mut loader, a.max_batches, 0);
    println!(
        "tokens: {} | loss: {:.4} | perplexity: {:.3} | {:.0} tok/s",
        stats.tokens,
        stats.loss,
        stats.perplexity(),
        stats.tokens as f64 / t0.elapsed().as_secs_f64()
    );
    Ok(())
}

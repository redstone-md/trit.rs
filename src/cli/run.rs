//! `trit generate` and `trit perplexity`.

use std::io::Write;
use std::path::PathBuf;

use clap::Args;

use super::common::{describe, describe_speculation, print_stats, CacheArgs, ModelArgs, SamplingArgs, SpeculationArgs, TemplateArgs};
use super::images::{with_images, ImageArgs};
use trit::data::{DataLoader, TokenDataset};
use trit::inference::{ChatMessage, Generation, GenerationConfig, Generator, MultimodalPrompt, Role, IMAGE_PLACEHOLDER};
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
    #[command(flatten)]
    pub speculation: SpeculationArgs,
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
    /// With `--image`, the prompt becomes one chat turn laid out by this
    /// template, the images before the text (unless the prompt places them
    /// itself with `<|vision_start|><|image_pad|><|vision_end|>`).
    #[command(flatten)]
    pub template: TemplateArgs,
    #[command(flatten)]
    pub images: ImageArgs,
}

pub fn generate(a: GenerateArgs) -> Result<()> {
    let sampling = a.sampling.config()?;
    let (model, tok) = a.model.load_for_inference()?;
    if a.verbose {
        eprintln!("model: {}", describe(&model));
    }
    let prompt = match &a.file {
        Some(f) => std::fs::read_to_string(f)?,
        None => a.prompt.clone(),
    };
    let images = a.images.load_all(&model)?;
    let mut cfg = GenerationConfig::for_tokenizer(a.n_predict, sampling, &tok, a.ignore_eos);
    let (mut text, mut stops) = (prompt.clone(), Vec::new());
    if !images.is_empty() && !prompt.contains(IMAGE_PLACEHOLDER) {
        let template = a.template.resolve(&tok);
        text = template.render(&[ChatMessage::new(Role::User, with_images(images.len(), &prompt))]);
        (cfg.stop_tokens, stops) = (template.stop_tokens(&tok), template.stop_strings());
    }
    let prompt_ids = MultimodalPrompt::from_text(&tok, &text, &images, model.vision().map(|v| v.config()))?;
    let ids = &prompt_ids.ids;
    let draft = a.speculation.load_draft(Some(&tok))?;
    let mut gen = a.cache.generator(&model, cfg.context_for(ids.len(), a.ctx.unwrap_or(model.config().max_seq_len))?)?;
    a.speculation.attach(&mut gen, draft.as_ref(), a.cache.cache_type)?;
    if let Some(line) = describe_speculation(&gen).filter(|_| a.verbose) {
        eprintln!("{line}");
    }
    gen.resume_with_images(ids, &prompt_ids.images);

    if images.is_empty() {
        print!("{prompt}");
    }
    let out = stream(&mut gen, &tok, ids, &cfg, &stops)?;
    println!();
    print_stats(&out.stats);
    Ok(())
}

/// Generate while printing decoded text to stdout as it arrives; generation
/// ends at any of `stops`, which are never printed.
pub(super) fn stream(
    gen: &mut Generator<'_>,
    tok: &AnyTokenizer,
    prompt: &[u32],
    cfg: &GenerationConfig,
    stops: &[String],
) -> Result<Generation> {
    let out = gen.generate_text(tok, prompt, cfg, stops, |piece| {
        let mut stdout = std::io::stdout().lock();
        let _ = write!(stdout, "{piece}");
        let _ = stdout.flush();
    })?;
    Ok(out.generation)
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

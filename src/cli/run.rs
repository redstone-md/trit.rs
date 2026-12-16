//! `trit generate` and `trit perplexity`.

use std::io::Write;
use std::path::PathBuf;

use clap::Args;

use super::common::{describe, describe_speculation, print_stats, CacheArgs, ModelArgs, SamplingArgs, SpeculationArgs};
use super::images::{with_images, ImageArgs};
use super::parse::positive;
use super::template::TemplateArgs;
use trit::data::{DataLoader, Dataset, TokenDataset};
use trit::inference::{ChatMessage, Generation, GenerationConfig, Generator, MultimodalPrompt, Role, IMAGE_PLACEHOLDER};
use trit::models::{Transformer, TransformerConfig};
use trit::storage::read_text;
use trit::tokenizer::{AnyTokenizer, Tokenizer};
use trit::{bail, Result, TritError};

#[derive(Args)]
// The chat template flags only apply with `--image`: the group derived for
// `LayoutArgs`, and `--no-think` (clap derives an empty group for
// `TemplateArgs`, which nests `LayoutArgs`).
#[command(mut_group("LayoutArgs", |g| g.requires("images")), mut_arg("no_think", |a| a.requires("images")))]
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
    #[arg(short = 'c', long, value_parser = positive)]
    pub ctx: Option<usize>,
    /// Keep generating after the end-of-text token.
    #[arg(long)]
    pub ignore_eos: bool,
    /// Print model information before generating.
    #[arg(short, long)]
    pub verbose: bool,
    #[command(flatten)]
    pub images: ImageArgs,
    /// With `--image`, the prompt becomes one chat turn laid out by this
    /// template, the images before the text. A prompt that places them
    /// itself with `<|vision_start|><|image_pad|><|vision_end|>` is used as it
    /// is, as is any prompt without `--image`, and these flags are refused.
    #[command(flatten, next_help_heading = "Chat template (with --image only)")]
    pub template: TemplateArgs,
}

pub fn generate(a: GenerateArgs) -> Result<()> {
    let sampling = a.sampling.config()?;
    let prompt = match &a.file {
        Some(f) => read_text(f)?,
        None => a.prompt.clone(),
    };
    let chat_turn = lays_out_chat_turn(&a, &prompt)?;
    let (model, tok, draft) = a.speculation.load_with(&a.model)?;
    if a.verbose {
        eprintln!("model: {}", describe(&model));
    }
    let images = a.images.load_all(&model)?;
    let mut cfg = GenerationConfig::for_tokenizer(a.n_predict, sampling, &tok, a.ignore_eos);
    let (mut text, mut stops) = (prompt.clone(), Vec::new());
    if chat_turn {
        let template = a.template.resolve(&tok);
        text = template.render(&[ChatMessage::new(Role::User, with_images(images.len(), &prompt))]);
        (cfg.stop_tokens, stops) = (template.stop_tokens(&tok), template.stop_strings());
    }
    let prompt_ids = MultimodalPrompt::from_text(&tok, &text, &images, model.vision().map(|v| v.config()))?;
    let ids = &prompt_ids.ids;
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

/// Whether `generate` lays out `prompt` as a chat turn: only with `--image`,
/// and not when the prompt places the images itself; it is then used as it
/// is, so the chat template flags are refused.
fn lays_out_chat_turn(a: &GenerateArgs, prompt: &str) -> Result<bool> {
    if a.images.images.is_empty() {
        return Ok(false);
    }
    let placed = prompt.contains(IMAGE_PLACEHOLDER);
    if placed && !a.template.is_default() {
        bail!(
            Config,
            "the prompt places its images itself and is used as it is, so --template, --no-think, --user-prefix and --assistant-prefix do not apply"
        );
    }
    Ok(!placed)
}

/// Generate while printing decoded text to stdout as it arrives; generation
/// ends at any of `stops`, which are never printed.
fn stream(gen: &mut Generator<'_>, tok: &AnyTokenizer, prompt: &[u32], cfg: &GenerationConfig, stops: &[String]) -> Result<Generation> {
    Ok(gen.generate_text(tok, prompt, cfg, stops, print_piece)?.generation)
}

/// Print generated text as it arrives.
pub(super) fn print_piece(piece: &str) {
    let mut stdout = std::io::stdout().lock();
    let _ = write!(stdout, "{piece}");
    let _ = stdout.flush();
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
    #[arg(long, default_value_t = 256, value_parser = positive)]
    pub seq_len: usize,
    #[arg(short, long, default_value_t = 4, value_parser = positive)]
    pub batch_size: usize,
    /// Upper bound on evaluated batches.
    #[arg(long, default_value_t = 64, value_parser = positive)]
    pub max_batches: usize,
}

pub fn perplexity(a: PerplexityArgs) -> Result<()> {
    let (loaded, tok) = a.model.load(&Default::default())?;
    let model: Transformer = loaded.model;
    let dataset = scored_tokens(&a, tok.as_ref(), model.config())?;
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

/// The tokens `trit perplexity` scores, in windows of `--seq-len` (at most
/// the model's context); fails when an id is outside the model's vocabulary
/// or when there are too few tokens for one window.
fn scored_tokens(a: &PerplexityArgs, tok: Option<&AnyTokenizer>, cfg: &TransformerConfig) -> Result<TokenDataset> {
    let seq = a.seq_len.min(cfg.max_seq_len);
    let dataset = match (&a.data, &a.text) {
        (Some(d), _) => TokenDataset::open(d, seq)?,
        (None, Some(t)) => {
            let tok = tok.ok_or_else(|| TritError::config("--text needs a tokenizer"))?;
            TokenDataset::from_tokens(tok.encode(&read_text(t)?), seq)
        }
        (None, None) => bail!(Config, "pass --data or --text"),
    };
    dataset.check_vocab(cfg.vocab_size)?;
    match dataset.num_tokens() {
        n if n < 2 => bail!(Config, "scoring needs at least 2 tokens, but the data has {n}"),
        n if dataset.is_empty() => {
            bail!(Config, "the data has {n} tokens, but scoring a window of {seq} needs {}; lower --seq-len to {} or less", seq + 1, n - 1)
        }
        _ => Ok(dataset),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use clap::error::ErrorKind;
    use clap::Parser;

    use super::*;
    use crate::cli::{Cli, Command};
    use trit::data::write_token_file;
    use trit::testing::TempDir;
    use trit::tokenizer::CharTokenizer;

    fn parse(args: &str) -> std::result::Result<Cli, clap::Error> {
        Cli::try_parse_from(std::iter::once("trit").chain(args.split_whitespace()))
    }

    #[test]
    fn chat_template_flags_of_generate_need_an_image() {
        assert!(parse("generate -m m.trit -p hi").is_ok());
        for flag in ["--no-think", "--template plain", "--user-prefix Q:", "--assistant-prefix A:"] {
            let err = parse(&format!("generate -m m.trit -p hi {flag}")).err().expect(flag);
            assert_eq!(err.kind(), ErrorKind::MissingRequiredArgument, "{flag}");
            assert!(parse(&format!("generate -m m.trit -p hi {flag} --image a.png")).is_ok(), "{flag}");
            assert!(parse(&format!("chat -m m.trit {flag}")).is_ok(), "{flag}");
        }
    }

    #[test]
    fn chat_template_flags_are_refused_when_the_prompt_places_its_images() {
        let turn = |args: &str| {
            let Command::Generate(a) = parse(&format!("generate -m m.trit {args}")).unwrap().command else { unreachable!() };
            lays_out_chat_turn(&a, &a.prompt)
        };
        assert!(!turn("-p hi").unwrap());
        assert!(turn("-p hi --image a.png --no-think").unwrap());
        let placed = format!("-p {IMAGE_PLACEHOLDER}hi --image a.png");
        assert!(!turn(&placed).unwrap());
        for flag in ["--no-think", "--template plain", "--user-prefix Q:", "--assistant-prefix A:"] {
            let err = turn(&format!("{placed} {flag}")).unwrap_err().to_string();
            assert!(err.contains("places its images itself"), "{flag}: {err}");
        }
    }

    #[test]
    fn window_and_batch_counts_must_be_positive() {
        let (data, all) = (["--seq-len", "-b"].as_slice(), ["--seq-len", "-b", "--max-batches"].as_slice());
        for (command, flags) in [("perplexity -m m.trit", all), ("train", data), ("finetune -m m.trit", data)] {
            for flag in flags {
                assert!(parse(&format!("{command} -d t.bin {flag} 1")).is_ok(), "{command} {flag}");
                let err = parse(&format!("{command} -d t.bin {flag} 0")).err().expect(flag);
                assert_eq!(err.kind(), ErrorKind::ValueValidation, "{command} {flag}");
            }
        }
    }

    fn args(data: Option<&Path>, text: Option<&Path>, seq_len: usize) -> PerplexityArgs {
        let model = ModelArgs { model: "m.trit".into(), tokenizer: None, adapter: None };
        PerplexityArgs { model, data: data.map(Into::into), text: text.map(Into::into), seq_len, batch_size: 4, max_batches: 64 }
    }

    #[test]
    fn perplexity_needs_ids_within_the_vocabulary_and_one_window() {
        let dir = TempDir::new("perplexity");
        let (data, text) = (dir.file("t.bin"), dir.file("t.txt"));
        let cfg = TransformerConfig::new(20, 16, 1, 2, 1, 64);
        write_token_file(&data, &[1, 2, 3, 19, 5, 6, 7, 8, 9]).unwrap();
        assert_eq!(scored_tokens(&args(Some(&data), None, 8), None, &cfg).unwrap().len(), 1);
        let err = scored_tokens(&args(Some(&data), None, 9), None, &cfg).err().unwrap().to_string();
        assert!(err.contains("the data has 9 tokens, but scoring a window of 9 needs 10; lower --seq-len to 8 or less"), "{err}");
        // Windows are at most the model's context.
        let err = scored_tokens(&args(Some(&data), None, 1000), None, &cfg).err().unwrap().to_string();
        assert!(err.contains("a window of 64 needs 65"), "{err}");

        write_token_file(&data, &[1, 2, 20, 4]).unwrap();
        let err = scored_tokens(&args(Some(&data), None, 2), None, &cfg).err().unwrap().to_string();
        assert!(err.contains("data contains token 20 but the vocabulary has 20 entries"), "{err}");

        let tok: AnyTokenizer = CharTokenizer::from_text("abc").into();
        std::fs::write(&text, "abcab").unwrap();
        assert_eq!(scored_tokens(&args(None, Some(&text), 4), Some(&tok), &cfg).unwrap().len(), 1);
        let err = scored_tokens(&args(None, Some(&text), 5), Some(&tok), &cfg).err().unwrap().to_string();
        assert!(err.contains("the data has 5 tokens"), "{err}");

        // A window needs at least 2 tokens, whatever --seq-len is.
        for (tokens, seq_len) in [(&[][..], 1), (&[3][..], 1), (&[3][..], 8)] {
            write_token_file(&data, tokens).unwrap();
            let err = scored_tokens(&args(Some(&data), None, seq_len), None, &cfg).err().unwrap().to_string();
            assert_eq!(err, format!("configuration error: scoring needs at least 2 tokens, but the data has {}", tokens.len()));
        }
    }
}

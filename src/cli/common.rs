//! Arguments and helpers shared by several commands.

use std::path::{Path, PathBuf};

use clap::Args;

use trit::dtype::{DType, F32_BYTES};
use trit::inference::{ChatTemplate, GenerationStats, Generator, SamplingConfig, Thinking};
use trit::io::{load_model, ExportOptions, LoadOptions, LoadedModel};
use trit::memory::format_bytes;
use trit::models::{KvCache, Transformer};
use trit::nn::Module;
use trit::quant::ActQuant;
use trit::tokenizer::{AnyTokenizer, Tokenizer};
use trit::{bail, Result, TritError};

/// Model location and tokenizer override.
#[derive(Args, Clone)]
pub struct ModelArgs {
    /// Model: `.trit` file, training checkpoint or HuggingFace directory.
    #[arg(short, long)]
    pub model: PathBuf,
    /// Tokenizer JSON (overrides the one embedded in the model).
    #[arg(long)]
    pub tokenizer: Option<PathBuf>,
}

/// Load a model with an optional tokenizer override (else the embedded one),
/// checking that the tokenizer fits the vocabulary.
pub fn load_with_tokenizer(model: &Path, tokenizer: Option<&Path>, opts: &LoadOptions) -> Result<(LoadedModel, Option<AnyTokenizer>)> {
    let loaded = load_model(model, opts)?;
    let tokenizer = match tokenizer {
        Some(p) => Some(AnyTokenizer::load(p)?),
        None => loaded.tokenizer.clone(),
    };
    if let Some(t) = &tokenizer {
        check_vocab(&loaded.model, t)?;
    }
    Ok((loaded, tokenizer))
}

impl ModelArgs {
    pub fn load(&self, opts: &LoadOptions) -> Result<(LoadedModel, Option<AnyTokenizer>)> {
        load_with_tokenizer(&self.model, self.tokenizer.as_deref(), opts)
    }

    /// Load for inference; a tokenizer is mandatory.
    pub fn load_for_inference(&self) -> Result<(Transformer, AnyTokenizer)> {
        let (loaded, tok) = self.load(&LoadOptions::default())?;
        let tok = tok.ok_or_else(|| TritError::config("no tokenizer embedded in the model; pass --tokenizer"))?;
        Ok((loaded.model, tok))
    }
}

/// KV cache storage flags.
#[derive(Args, Clone)]
pub struct CacheArgs {
    /// KV cache element type: f16, bf16 or f32 (16-bit halves memory and
    /// attention bandwidth; default f16 on CPUs with F16C, else f32).
    #[arg(long = "cache-type", visible_alias = "ctk", default_value_t = KvCache::default_dtype(), value_parser = parse_cache_type)]
    pub cache_type: DType,
}

fn parse_cache_type(s: &str) -> Result<DType> {
    let dtype: DType = s.parse()?;
    KvCache::check_dtype(dtype)?;
    Ok(dtype)
}

impl CacheArgs {
    /// Generator over `model` with a cache of this type for `context` tokens.
    pub fn generator<'m>(&self, model: &'m Transformer, context: usize) -> Result<Generator<'m>> {
        Generator::with_cache(model, context, self.cache_type)
    }
}

/// Context of `trit chat` and `trit serve` unless `--ctx` is given: imported
/// models allow 32k tokens, whose KV cache alone would not fit small boards.
const DEFAULT_CHAT_CONTEXT: usize = 8192;

/// Context size for a chat: `ctx`, else the model's maximum up to 8192 tokens.
pub fn chat_context(ctx: Option<usize>, model: &Transformer) -> usize {
    ctx.unwrap_or(model.config().max_seq_len.min(DEFAULT_CHAT_CONTEXT))
}

/// Chat template choice.
#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum TemplateArg {
    Auto,
    Plain,
    Chatml,
}

/// Chat prompt layout flags.
#[derive(Args, Clone)]
pub struct TemplateArgs {
    /// User prefix of the plain template.
    #[arg(long, default_value = "User: ")]
    pub user_prefix: String,
    /// Assistant prefix of the plain template.
    #[arg(long, default_value = "Assistant:")]
    pub assistant_prefix: String,
    /// Prompt layout: ChatML when the tokenizer has its markers, else the
    /// plain user/assistant prefixes.
    #[arg(long, value_enum, default_value_t = TemplateArg::Auto)]
    pub template: TemplateArg,
    /// Skip Qwen3-style reasoning: pre-fill an empty `<think>` block (the
    /// layout of Ternary-Bonsai's chat template). By default models whose
    /// tokenizer knows `<think>` reason first (`<think>\n` is pre-filled, the
    /// layout of Maple's chat template).
    #[arg(long)]
    pub no_think: bool,
}

impl TemplateArgs {
    /// The selected template (`auto` inspects `tokenizer`).
    pub fn resolve(&self, tokenizer: &dyn Tokenizer) -> ChatTemplate {
        let plain = ChatTemplate::Plain { user: self.user_prefix.clone(), assistant: self.assistant_prefix.clone() };
        let think = !self.no_think;
        match self.template {
            TemplateArg::Auto => ChatTemplate::detect(tokenizer, think, plain),
            TemplateArg::Plain => plain,
            TemplateArg::Chatml => ChatTemplate::ChatMl { think: Thinking::detect(tokenizer, think) },
        }
    }
}

/// Sampling flags (llama.cpp naming).
#[derive(Args, Clone)]
pub struct SamplingArgs {
    /// Sampling temperature (0 = greedy).
    #[arg(long = "temp", default_value_t = SamplingConfig::DEFAULT.temperature)]
    pub temperature: f32,
    #[arg(long, default_value_t = SamplingConfig::DEFAULT.top_k)]
    pub top_k: usize,
    #[arg(long, default_value_t = SamplingConfig::DEFAULT.top_p)]
    pub top_p: f32,
    #[arg(long, default_value_t = SamplingConfig::DEFAULT.min_p)]
    pub min_p: f32,
    #[arg(long = "repeat-penalty", default_value_t = SamplingConfig::DEFAULT.repetition_penalty)]
    pub repetition_penalty: f32,
    #[arg(long = "repeat-last-n", default_value_t = SamplingConfig::DEFAULT.repetition_window)]
    pub repetition_window: usize,
    /// Random seed (default: random).
    #[arg(long)]
    pub seed: Option<u64>,
}

impl SamplingArgs {
    pub fn config(&self) -> SamplingConfig {
        SamplingConfig {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
            repetition_penalty: self.repetition_penalty,
            repetition_window: self.repetition_window,
            seed: self.seed,
        }
    }
}

fn check_vocab(model: &Transformer, tok: &AnyTokenizer) -> Result<()> {
    if tok.vocab_size() > model.config().vocab_size {
        bail!(Config, "tokenizer has {} tokens but the model vocabulary is {}", tok.vocab_size(), model.config().vocab_size);
    }
    Ok(())
}

/// Print llama.cpp-style timing statistics to stderr.
pub fn print_stats(s: &GenerationStats) {
    eprintln!(
        "\nprompt eval: {:>5} tokens in {:>8.1} ms ({:>8.2} tok/s)\n       eval: {:>5} tokens in {:>8.1} ms ({:>8.2} tok/s)",
        s.prompt_tokens,
        s.prefill_secs * 1e3,
        s.prefill_tokens_per_sec(),
        s.generated_tokens,
        s.decode_secs * 1e3,
        s.decode_tokens_per_sec()
    );
    if s.vision_secs > 0.0 {
        eprintln!("     vision: {:>8.1} ms of the prompt eval in the vision tower", s.vision_secs * 1e3);
    }
}

/// Read all text files given directly or found (recursively) in directories.
pub fn read_corpus(paths: &[PathBuf]) -> Result<Vec<(PathBuf, String)>> {
    let mut files = Vec::new();
    for p in paths {
        collect_files(p, &mut files)?;
    }
    if files.is_empty() {
        bail!(Config, "no input text files found");
    }
    files.sort();
    files.into_iter().map(|p| Ok((p.clone(), std::fs::read_to_string(&p)?))).collect()
}

fn collect_files(path: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if path.is_dir() {
        for entry in std::fs::read_dir(path)? {
            collect_files(&entry?.path(), out)?;
        }
    } else if path.is_file() {
        let text_like = path
            .extension()
            .and_then(|e| e.to_str())
            .is_none_or(|e| matches!(e.to_ascii_lowercase().as_str(), "txt" | "md" | "text" | "csv" | "json" | "jsonl"));
        if text_like {
            out.push(path.to_path_buf());
        }
    } else {
        bail!(Config, "{} does not exist", path.display());
    }
    Ok(())
}

/// One-paragraph description of a model.
pub fn describe(model: &Transformer) -> String {
    let c = model.config();
    let lora = c.lora.as_ref().map(|l| format!(", LoRA r={} on {:?}", l.rank, l.targets)).unwrap_or_default();
    format!(
        "{} layers, hidden {}, {}, heads {}/{} (q/kv), head dim {}, vocab {}, ctx {}, {:?} projections{}{}\n\
         parameters: {:.2} M total, {:.2} M trainable; {}",
        c.num_layers,
        c.hidden_size,
        match c.moe {
            Some(m) => format!("{} experts × ffn {} (top-{})", m.num_experts, m.expert_intermediate_size, m.experts_per_token),
            None => format!("ffn {}", c.intermediate_size),
        },
        c.num_heads,
        c.num_kv_heads,
        c.head_dim,
        c.vocab_size,
        c.max_seq_len,
        c.projection,
        match c.act_quant() {
            ActQuant::None => "",
            ActQuant::Token => " + int8 activations",
            ActQuant::Block => " + int8 activations (per 128-block scales)",
        },
        lora,
        model.num_parameters() as f64 / 1e6,
        model.num_trainable_parameters() as f64 / 1e6,
        weight_memory(model),
    ) + &describe_vision(model)
}

/// A line about the vision tower, if the model has one.
fn describe_vision(model: &Transformer) -> String {
    let Some(v) = model.vision() else { return String::new() };
    let c = v.config();
    let bytes: usize = v.named_buffers().iter().map(|(_, b)| b.bytes()).sum::<usize>()
        + v.named_parameters().iter().map(|(_, t)| t.numel() * F32_BYTES).sum::<usize>();
    format!(
        "\nvision: {} blocks, hidden {}, {} heads, patch {}×{} (merge {}×{}), {:.1} M parameters in {}; images resized to {}–{} pixels",
        c.depth,
        c.hidden_size,
        c.num_heads,
        c.patch_size,
        c.patch_size,
        c.spatial_merge_size,
        c.spatial_merge_size,
        c.num_params() as f64 / 1e6,
        format_bytes(bytes as u64),
        c.preprocessing.min_pixels,
        c.preprocessing.max_pixels,
    )
}

/// Weight memory of a loaded inference model, or the packed size a latent one would have.
fn weight_memory(model: &Transformer) -> String {
    let buffers = model.named_buffers();
    if buffers.is_empty() {
        let c = model.config();
        return format!(
            "packed size ≈ {}",
            format_bytes(c.packed_bytes(ExportOptions::DEFAULT_DENSE_DTYPE.float_size().unwrap_or(F32_BYTES)))
        );
    }
    let dense: usize = model.named_parameters().iter().map(|(_, t)| t.numel() * F32_BYTES).sum();
    format!("weights in memory {}", format_bytes((buffers.iter().map(|(_, b)| b.bytes()).sum::<usize>() + dense) as u64))
}

//! Arguments and helpers shared by several commands.

use std::path::{Path, PathBuf};

use clap::Args;

use super::parse::dtype_with;
use trit::dtype::{DType, F32_BYTES};
use trit::inference::{
    check_same_vocabulary, ChatTemplate, Drafter, GenerationStats, Generator, MtpDrafter, SamplingConfig, SpeculationConfig, Speculator,
    Thinking,
};
use trit::io::{load_model, load_tokenizer, ExportOptions, LoadOptions, LoadedModel, ModelFormat};
use trit::memory::format_bytes;
use trit::models::{KvCache, Transformer};
use trit::nn::Module;
use trit::quant::ActQuant;
use trit::storage::read_text;
use trit::tokenizer::{AnyTokenizer, Tokenizer};
use trit::{bail, Result, TritError};

/// Model location and tokenizer override.
#[derive(Args, Clone)]
pub struct ModelArgs {
    /// Model: `.trit` file, GGUF file, training checkpoint (`.safetensors`)
    /// or HuggingFace directory (safetensors or MLX weights).
    #[arg(short, long)]
    pub model: PathBuf,
    /// Tokenizer JSON, or a model whose tokenizer to use (overrides the one
    /// embedded in the model).
    #[arg(long)]
    pub tokenizer: Option<PathBuf>,
}

/// Load a model with an optional tokenizer override (else the embedded one),
/// checking that the tokenizer fits the vocabulary.
pub fn load_with_tokenizer(model: &Path, tokenizer: Option<&Path>, opts: &LoadOptions) -> Result<(LoadedModel, Option<AnyTokenizer>)> {
    // The override first: a wrong path fails before the slow model load.
    let tokenizer = tokenizer.map(load_tokenizer).transpose()?;
    let loaded = load_model(model, opts)?;
    let tokenizer = tokenizer.or_else(|| loaded.tokenizer.clone());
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
    /// attention bandwidth; default f16 where the 16-bit kernels are
    /// vectorised: x86-64 with AVX2, FMA and F16C, or AArch64; else f32).
    #[arg(long = "cache-type", visible_alias = "ctk", default_value_t = KvCache::default_dtype(), value_parser = parse_cache_type)]
    pub cache_type: DType,
}

fn parse_cache_type(s: &str) -> Result<DType> {
    dtype_with(s, KvCache::check_dtype)
}

impl CacheArgs {
    /// Generator over `model` with a cache of this type for `context` tokens.
    pub fn generator<'m>(&self, model: &'m Transformer, context: usize) -> Result<Generator<'m>> {
        Generator::with_cache(model, context, self.cache_type)
    }
}

/// Speculative decoding flags.
#[derive(Args, Clone)]
pub struct SpeculationArgs {
    /// Draft model (`.trit`, GGUF, ...) with the same tokenizer: it guesses the next
    /// tokens, which the model checks all in one pass (faster when the
    /// guesses are good; greedy output is unchanged, sampled output keeps the
    /// model's distribution).
    #[arg(long)]
    pub draft: Option<PathBuf>,
    /// Guess with the model's own multi-token prediction head (added to a
    /// `.trit` file by `trit convert --mtp`) instead of a draft model.
    #[arg(long, conflicts_with = "draft")]
    pub mtp: bool,
    /// Most guessed tokens per pass (up to 255).
    #[arg(long, default_value_t = SpeculationConfig::DEFAULT_MAX_DRAFT)]
    pub draft_max: usize,
    /// Always guess `--draft-max` tokens (by default fewer after rejections,
    /// more after full acceptance).
    #[arg(long)]
    pub draft_fixed: bool,
    /// Guess by prompt lookup: continue the latest earlier occurrence of the
    /// context's last n-gram (code edits, quotes; tried before `--draft` and `--mtp`).
    #[arg(long)]
    pub lookup: bool,
    /// Shortest n-gram prompt lookup matches (default: 2; with `--draft`, 8:
    /// the draft model guesses better than shorter matches do).
    #[arg(long)]
    pub lookup_ngram: Option<usize>,
}

impl SpeculationArgs {
    /// Load `model` for inference, then the draft model, if any; the draft
    /// is checked to be a model first, so that a wrong path fails quickly.
    pub fn load_with(&self, model: &ModelArgs) -> Result<(Transformer, AnyTokenizer, Option<Transformer>)> {
        if let Some(path) = &self.draft {
            ModelFormat::detect(path)?;
        }
        let (model, tokenizer) = model.load_for_inference()?;
        let draft = self.load_draft(Some(&tokenizer))?;
        Ok((model, tokenizer, draft))
    }

    /// Load the draft model, if any, refusing one whose tokenizer differs
    /// from the model's `tokenizer`.
    pub fn load_draft(&self, tokenizer: Option<&AnyTokenizer>) -> Result<Option<Transformer>> {
        let Some(path) = &self.draft else { return Ok(None) };
        let loaded = load_model(path, &LoadOptions::default())?;
        match (tokenizer, &loaded.tokenizer) {
            (Some(t), Some(d)) => check_same_vocabulary(t, d).map_err(|e| e.at(path))?,
            (Some(_), None) => bail!(Config, "{} embeds no tokenizer to compare with the model's", path.display()),
            (None, _) => {}
        }
        Ok(Some(loaded.model))
    }

    /// Let `generator` decode speculatively with `draft` (from
    /// [`SpeculationArgs::load_draft`], its cache keeping as many checkpoints)
    /// or the model's prediction head, and/or prompt lookup; no-op without any.
    pub fn attach<'m>(&self, generator: &mut Generator<'m>, draft: Option<&'m Transformer>, cache: DType) -> Result<()> {
        let capacity = generator.context_capacity();
        let drafter = match draft {
            Some(m) => Some(Drafter::Model(Generator::with_checkpoints(m, capacity, cache, generator.max_checkpoints())?)),
            None if self.mtp => Some(Drafter::Mtp(MtpDrafter::new(generator.model(), capacity, cache)?)),
            None => None,
        };
        if drafter.is_none() && !self.lookup {
            return Ok(());
        }
        let ngram = self.lookup_ngram.unwrap_or_else(|| SpeculationConfig::default_lookup_ngram(drafter.as_ref()));
        let cfg = SpeculationConfig { max_draft: self.draft_max, lookup: self.lookup.then_some(ngram), adaptive: !self.draft_fixed };
        generator.set_speculator(Some(Speculator::new(cfg, drafter)?))
    }
}

/// One line describing the speculative decoding of `generator`, if any.
pub fn describe_speculation(generator: &Generator<'_>) -> Option<String> {
    let s = generator.speculator()?;
    let c = s.config();
    let mut sources = Vec::new();
    if let Some(n) = c.lookup {
        sources.push(format!("prompt lookup (n-grams ≥ {n})"));
    }
    let cache = format_bytes(s.cache_bytes() as u64);
    match s.drafter() {
        Some(Drafter::Model(d)) => {
            let cfg = d.model().config();
            sources.push(format!("draft model ({} layers, hidden {}; cache {cache})", cfg.num_layers, cfg.hidden_size));
        }
        Some(Drafter::Mtp(m)) => {
            sources.push(format!("multi-token prediction head ({} layers; cache {cache})", m.model().config().mtp_layers))
        }
        None => {}
    }
    Some(format!(
        "speculative decoding: {}, up to {} tokens per pass{}",
        sources.join(" + "),
        c.max_draft,
        if c.adaptive { " (adaptive)" } else { "" }
    ))
}

/// Context of `trit chat` and `trit serve` unless `--ctx` is given: imported
/// models allow 32k tokens, whose KV cache alone would not fit small boards.
const DEFAULT_CHAT_CONTEXT: usize = 8192;

/// Context size for a chat: `ctx`, else the model's maximum up to 8192
/// tokens; refused when it cannot hold the shortest exchange after `system`
/// (see [`check_context`]).
pub fn chat_context(
    ctx: Option<usize>,
    model: &Transformer,
    template: &ChatTemplate,
    tokenizer: &dyn Tokenizer,
    system: &str,
) -> Result<usize> {
    let context = ctx.unwrap_or(DEFAULT_CHAT_CONTEXT).min(model.config().max_seq_len);
    check_context(context, tokenizer, template, system)?;
    Ok(context)
}

/// Fails when a context of `capacity` tokens cannot hold the shortest
/// exchange: a first turn with a one-token message, and one token of reply.
pub(super) fn check_context(capacity: usize, tok: &dyn Tokenizer, template: &ChatTemplate, system: &str) -> Result<()> {
    let needed = tok.encode_prompt(&template.turn(system, true, false, ""))?.len() + 2;
    if capacity < needed {
        let layout = if system.is_empty() { "chat template" } else { "chat template and system prompt" };
        bail!(Config, "a context of {capacity} tokens cannot hold a chat turn, which takes {needed} with this {layout}; raise --ctx");
    }
    Ok(())
}

/// Chat template choice.
#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum TemplateArg {
    Auto,
    Plain,
    Chatml,
}

/// Default prefixes of the plain template.
const USER_PREFIX: &str = "User: ";
const ASSISTANT_PREFIX: &str = "Assistant:";

/// Chat prompt layout flags.
#[derive(Args, Clone)]
pub struct TemplateArgs {
    /// User prefix of the plain template.
    #[arg(long, default_value = USER_PREFIX)]
    pub user_prefix: String,
    /// Assistant prefix of the plain template.
    #[arg(long, default_value = ASSISTANT_PREFIX)]
    pub assistant_prefix: String,
    /// Prompt layout: ChatML when the tokenizer has its markers, else the
    /// plain user/assistant prefixes.
    #[arg(long, value_enum, default_value_t = TemplateArg::Auto)]
    pub template: TemplateArg,
    /// Skip Qwen3-style reasoning: pre-fill an empty `<think>` block (the
    /// layout of Ternary-Bonsai's chat template, also chosen by default when
    /// the model's own template, kept from its GGUF or HuggingFace source,
    /// does so; `.trit` files converted by earlier versions keep no template,
    /// so pass this flag for Bonsai ones or convert them again). Otherwise
    /// models whose tokenizer knows `<think>` reason first (`<think>\n` is
    /// pre-filled, the layout of Maple's chat template).
    #[arg(long)]
    pub no_think: bool,
}

impl TemplateArgs {
    /// Whether every flag keeps its default value.
    pub fn is_default(&self) -> bool {
        let given = (self.user_prefix.as_str(), self.assistant_prefix.as_str(), self.template, self.no_think);
        given == (USER_PREFIX, ASSISTANT_PREFIX, TemplateArg::Auto, false)
    }

    /// The selected template (`auto` inspects `tokenizer`), with a note on
    /// stderr when it pre-fills reasoning without knowing that the model does.
    pub fn resolve(&self, tokenizer: &dyn Tokenizer) -> ChatTemplate {
        let plain = ChatTemplate::Plain { user: self.user_prefix.clone(), assistant: self.assistant_prefix.clone() };
        let think = !self.no_think;
        let template = match self.template {
            TemplateArg::Auto => ChatTemplate::detect(tokenizer, think, plain),
            TemplateArg::Plain => plain,
            TemplateArg::Chatml => ChatTemplate::ChatMl { think: Thinking::detect(tokenizer, think) },
        };
        if template.reasoning_is_guessed(tokenizer) {
            eprintln!(
                "note: replies start with reasoning (`<think>`), but the model's own chat template is unknown (`.trit` files \
                 converted by earlier versions keep none): pass --no-think for models that answer straight away, such as \
                 Ternary-Bonsai, whose tool calls otherwise end up in the reasoning, or convert the model again"
            );
        }
        template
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
    /// The settings of these flags; fails when they are not [valid](SamplingConfig::validate).
    pub fn config(&self) -> Result<SamplingConfig> {
        let config = SamplingConfig {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
            repetition_penalty: self.repetition_penalty,
            repetition_window: self.repetition_window,
            seed: self.seed,
        };
        config.validate()?;
        Ok(config)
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
    print_draft_stats(s);
}

/// Print the acceptance of speculative decoding to stderr (if it guessed at all).
pub fn print_draft_stats(s: &GenerationStats) {
    if s.draft_tokens > 0 {
        eprintln!(
            "      draft: {:>5} tokens, {} accepted ({:.1}%); {} passes for {} tokens; guessing took {:.1} ms",
            s.draft_tokens,
            s.accepted_tokens,
            100.0 * s.acceptance_rate(),
            s.decode_passes,
            s.generated_tokens,
            s.draft_secs * 1e3
        );
    }
}

/// Extensions of the files read from input directories.
const TEXT_EXTENSIONS: [&str; 6] = ["txt", "md", "text", "csv", "json", "jsonl"];

/// Read the text files named in `paths`, whatever their extension, and those
/// found (recursively) in its directories.
pub fn read_corpus(paths: &[PathBuf]) -> Result<Vec<(PathBuf, String)>> {
    let (mut files, mut skipped) = (Vec::new(), 0);
    for p in paths {
        if p.is_dir() {
            collect_text_files(p, &mut files, &mut skipped)?;
        } else if p.is_file() {
            files.push(p.clone());
        } else {
            bail!(Config, "{} does not exist", p.display());
        }
    }
    if skipped > 0 {
        eprintln!("note: skipped {skipped} files in the input directories without a text extension ({})", TEXT_EXTENSIONS.join(", "));
    }
    if files.is_empty() {
        bail!(Config, "no input text files found");
    }
    files.sort();
    files.dedup();
    files.into_iter().map(|p| Ok((p.clone(), read_text(&p)?))).collect()
}

/// Add the files with a text extension under `dir` to `out`, counting the
/// others in `skipped`; hidden entries (`.git`, ...) are left out.
fn collect_text_files(dir: &Path, out: &mut Vec<PathBuf>, skipped: &mut usize) -> Result<()> {
    for entry in std::fs::read_dir(dir).map_err(|e| TritError::io_at(dir, e))? {
        let path = entry.map_err(|e| TritError::io_at(dir, e))?.path();
        if path.file_name().is_some_and(|n| n.to_string_lossy().starts_with('.')) {
            continue;
        }
        if path.is_dir() {
            collect_text_files(&path, out, skipped)?;
        } else if path.extension().is_some_and(|e| TEXT_EXTENSIONS.iter().any(|t| e.eq_ignore_ascii_case(t))) {
            out.push(path);
        } else {
            *skipped += 1;
        }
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
    ) + &describe_kv(model)
        + &describe_vision(model)
        + &describe_mtp(model)
}

/// A line about the KV cache: its size per token and KV sharing.
fn describe_kv(model: &Transformer) -> String {
    let c = model.config();
    let dtype = KvCache::default_dtype();
    let per_token = c.kv_cache_bytes(1, 1, dtype, 0) - c.kv_cache_bytes(1, 0, dtype, 0);
    if per_token == 0 {
        return String::new();
    }
    let sharing = match c.kv_shared_layers {
        0 => String::new(),
        n => format!("; the last {n} of {} layers reuse earlier layers' keys and values", c.num_layers),
    };
    format!("\nKV cache: {} per token ({dtype}){sharing}", format_bytes(per_token))
}

/// A line about the multi-token prediction head, if the model has one.
fn describe_mtp(model: &Transformer) -> String {
    let Some(head) = model.mtp() else { return String::new() };
    format!(
        "\nmulti-token prediction head: {} layer(s), {:.1} M parameters in {} (guesses with --mtp)",
        model.config().mtp_layers,
        head.num_parameters() as f64 / 1e6,
        format_bytes(module_bytes(head))
    )
}

/// Bytes of the weights of `module` in memory.
fn module_bytes(module: &dyn Module) -> u64 {
    let frozen: usize = module.named_buffers().iter().map(|(_, b)| b.bytes()).sum();
    (frozen + module.named_parameters().iter().map(|(_, t)| t.numel() * F32_BYTES).sum::<usize>()) as u64
}

/// A line about the vision tower, if the model has one.
fn describe_vision(model: &Transformer) -> String {
    let Some(v) = model.vision() else { return String::new() };
    let c = v.config();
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
        format_bytes(module_bytes(v)),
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

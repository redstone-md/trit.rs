//! `trit bench`: kernel throughput and end-to-end generation speed.

use std::path::PathBuf;
use std::time::Instant;

use clap::builder::PossibleValuesParser;
use clap::Args;

use super::common::{describe, describe_speculation, print_draft_stats, CacheArgs, SpeculationArgs};
use super::parse::{context_length, positive};
use trit::dtype::F32_BYTES;
use trit::improve::RolloutConfig;
use trit::inference::{GenerationConfig, GenerationStats, SamplingConfig};
use trit::io::{export_trit, load_model, ExportOptions, LoadOptions};
use trit::kernels::{gemm, ternary};
use trit::memory::{format_bytes, MemoryBudget};
use trit::models::{preset_names, Transformer, TransformerConfig};
use trit::quant::{ActQuant, PackedTernary, TernaryLayout};
use trit::stats::Spread;
use trit::Result;

#[derive(Args)]
pub struct BenchArgs {
    /// Model to benchmark: `.trit`, GGUF, checkpoint or HuggingFace directory
    /// (default: a random model built from --preset).
    #[arg(short, long)]
    pub model: Option<PathBuf>,
    /// LoRA adapter to apply to the model (see `trit finetune --adapter-out`).
    #[arg(long, value_name = "FILE", requires = "model")]
    pub adapter: Option<PathBuf>,
    #[arg(long, default_value = "small", value_parser = PossibleValuesParser::new(preset_names()))]
    pub preset: String,
    /// Square matrix size for kernel benchmarks (refused when its matrices
    /// do not fit in the available memory).
    #[arg(long, default_value_t = 2048, value_parser = positive)]
    pub dim: usize,
    #[arg(long, default_value_t = 128, value_parser = context_length)]
    pub prompt_tokens: usize,
    #[arg(long, default_value_t = 64)]
    pub gen_tokens: usize,
    /// Decode this many samples of the prompt together (as `trit serve`
    /// does for `n` choices) and report their combined speed.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    pub samples: u32,
    /// Draw the tokens as `trit improve` samples replies (temperature 0.7,
    /// top-p 0.95 and min-p 0.05 over the whole vocabulary, seeded) rather
    /// than greedily, so that the sampler's time is measured too.
    #[arg(long)]
    pub sampled: bool,
    /// Generate this many times and report the median, smallest and largest
    /// speed (one run varies with the load of the machine).
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    pub repeat: u32,
    /// Print the generation speeds as one JSON object on standard output
    /// (the rest of the report goes to standard error), for scripts.
    #[arg(long)]
    pub json: bool,
    /// Skip kernel benchmarks.
    #[arg(long)]
    pub no_kernels: bool,
    /// Also benchmark the training kernels (input gradients through frozen
    /// ternary weights, as in LoRA fine-tuning).
    #[arg(long)]
    pub train: bool,
    #[command(flatten)]
    pub cache: CacheArgs,
    #[command(flatten)]
    pub speculation: SpeculationArgs,
}

/// Best-of-`reps` wall time of `f` in seconds.
fn time(reps: usize, mut f: impl FnMut()) -> f64 {
    f();
    (0..reps)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64()
        })
        .fold(f64::INFINITY, f64::min)
}

/// Token counts of the kernel table: batch-1 decoding, speculative
/// verification batches and a prefill chunk.
const KERNEL_TOKENS: [usize; 5] = [1, 2, 4, 8, 32];

/// A `Planar2` copy of `w` with random `f16` block scales (as in group-ternary models).
fn with_random_block_scales(w: &PackedTernary) -> PackedTernary {
    let scales: Vec<f32> = trit::Tensor::randn([w.rows() * w.blocks()]).to_vec().iter().map(|v| 0.5 + v.abs()).collect();
    let mut bytes = vec![0u8; scales.len() * trit::dtype::HALF_BYTES];
    trit::dtype::Half::F16.encode_into(&scales, &mut bytes);
    w.clone().with_block_scales(trit::storage::ByteStorage::owned(bytes)).expect("one scale per block")
}

fn kernels(dim: usize, out: Report) {
    out.line(format_args!("kernels: [{dim} × {dim}] weights, ISA {:?}, {} threads", ternary::isa(), rayon::current_num_threads()));
    trit::manual_seed(0);
    let w = trit::Tensor::randn([dim, dim]).to_vec();
    let planar = PackedTernary::quantize(&w, dim, dim, TernaryLayout::Planar2).expect("valid shape");
    let onehot = planar.to_layout(TernaryLayout::OneHot3);
    let blocked = with_random_block_scales(&planar);
    let f32_bytes = dim * dim * F32_BYTES;
    out.line(format_args!(
        "  weight memory: f32 {} | ternary 3-bit {} | ternary 2-bit {}",
        format_bytes(f32_bytes as u64),
        format_bytes(onehot.bytes().len() as u64),
        format_bytes(planar.bytes().len() as u64)
    ));
    out.line(format_args!(
        "  {:<16} {:>6} {:>10} {:>10} {:>12} {:>9} {:>9}",
        "kernel", "tokens", "ms", "GOP/s", "weights GB/s", "vs f32", "vs 1 tok"
    ));
    let mut single = Vec::new();
    for tokens in KERNEL_TOKENS {
        let x = trit::Tensor::randn([tokens, dim]).to_vec();
        let mut y = vec![0.0; tokens * dim];
        let ops = 2.0 * (tokens * dim * dim) as f64 / 1e9;
        let q = ternary::QuantizedRows::quantize(&x, dim);
        let qb = ternary::QuantizedRows::quantize_with(&x, dim, ActQuant::Block);
        let rows: [(&str, usize, f64); 5] = [
            ("f32 dense", f32_bytes, time(5, || gemm::matmul_nt(&x, &w, &mut y, tokens, dim, dim, false))),
            ("tern f32 act", planar.bytes().len(), time(5, || ternary::matmul_f32(&x, tokens, &planar, &mut y))),
            ("tern i8 3-bit", onehot.bytes().len(), time(5, || ternary::matmul_i8(&q, &onehot, &mut y))),
            ("tern i8 2-bit", planar.bytes().len(), time(5, || ternary::matmul_i8(&q, &planar, &mut y))),
            // Bonsai-style: f16 scale per 128 weights, int8 activations scaled per 128.
            ("tern i8 2b block", planar.bytes().len(), time(5, || ternary::matmul_i8(&qb, &blocked, &mut y))),
        ];
        if single.is_empty() {
            single = rows.iter().map(|r| r.2).collect();
        }
        let base = rows[0].2;
        for ((name, bytes, secs), one) in rows.into_iter().zip(&single) {
            out.line(format_args!(
                "  {name:<16} {tokens:>6} {:>10.3} {:>10.2} {:>12.2} {:>8.1}× {:>8.1}×",
                secs * 1e3,
                ops / secs,
                bytes as f64 / secs / 1e9,
                base / secs,
                secs / one
            ));
        }
    }
}

/// Token counts of the training kernel table (micro-batches of a fine-tune).
const TRAIN_TOKENS: [usize; 3] = [64, 256, 512];

/// Input-gradient kernel `dy · W` of block-scaled ternary weights: the tiled
/// product on `Planar2` codes and the row-by-row kernel of other layouts.
fn train_kernels(dim: usize, out: Report) {
    out.line(format_args!("training kernels: dy · W through [{dim} × {dim}] block-scaled ternary weights"));
    trit::manual_seed(1);
    let w = trit::Tensor::randn([dim, dim]).to_vec();
    let planar = with_random_block_scales(&PackedTernary::quantize(&w, dim, dim, TernaryLayout::Planar2).expect("valid shape"));
    let onehot = planar.to_layout(TernaryLayout::OneHot3);
    out.line(format_args!("  {:<16} {:>6} {:>10} {:>10} {:>9}", "kernel", "tokens", "ms", "GFLOP/s", "vs rows"));
    for tokens in TRAIN_TOKENS {
        let dy = trit::Tensor::randn([tokens, dim]).to_vec();
        let mut dx = vec![0.0; tokens * dim];
        let flops = 2.0 * (tokens * dim * dim) as f64 / 1e9;
        let rows = time(2, || ternary::matmul_transposed_f32(&dy, tokens, &onehot, &mut dx));
        let tiled = time(2, || ternary::matmul_transposed_f32(&dy, tokens, &planar, &mut dx));
        for (name, secs) in [("rows (3-bit)", rows), ("tiled (2-bit)", tiled)] {
            out.line(format_args!("  {name:<16} {tokens:>6} {:>10.3} {:>10.2} {:>8.1}×", secs * 1e3, flops / secs, rows / secs));
        }
    }
}

fn random_packed_model(preset: &str) -> Result<Transformer> {
    let cfg = TransformerConfig::preset(preset, 32000)?;
    let path = std::env::temp_dir().join(format!("trit-bench-{}.trit", std::process::id()));
    export_trit(&path, &Transformer::new(cfg)?, None, &ExportOptions::default())?;
    let model = load_model(&path, &LoadOptions::default())?.model;
    std::fs::remove_file(&path).ok();
    Ok(model)
}

/// How `s` draws tokens: `greedy`, or the settings that shape the
/// distribution, e.g. `temperature 0.7, top-p 0.95, min-p 0.05, seed 0`.
fn describe_sampling(s: &SamplingConfig) -> String {
    if s.is_greedy() {
        return "greedy".into();
    }
    let mut parts = vec![format!("temperature {}", s.temperature)];
    parts.extend((s.top_k > 0).then(|| format!("top-k {}", s.top_k)));
    parts.extend((s.top_p < 1.0).then(|| format!("top-p {}", s.top_p)));
    parts.extend((s.min_p > 0.0).then(|| format!("min-p {}", s.min_p)));
    parts.extend((s.repetition_penalty != 1.0).then(|| format!("repetition penalty {}", s.repetition_penalty)));
    parts.extend(s.seed.map(|seed| format!("seed {seed}")));
    parts.join(", ")
}

/// Where the human-readable report goes: standard output, or standard error
/// when standard output holds the JSON report.
#[derive(Clone, Copy)]
struct Report {
    json: bool,
}

impl Report {
    fn line(self, text: std::fmt::Arguments<'_>) {
        if self.json {
            eprintln!("{text}");
        } else {
            println!("{text}");
        }
    }
}

/// Bytes the kernel benchmarks of `dim` allocate at most: two `f32` copies
/// of the weights while they are drawn, and their packed layouts (under one
/// more `f32` per weight); `None` past the address space.
fn kernel_bytes(dim: usize) -> Option<u64> {
    let weights = dim.checked_mul(dim)?.checked_mul(3 * F32_BYTES)?;
    u64::try_from(weights).ok()
}

/// Speeds of repeated generations, as `--json` prints them.
#[derive(serde::Serialize)]
struct Speeds {
    runs: usize,
    prompt_tokens: usize,
    generated_tokens: usize,
    samples: u32,
    prefill_tokens_per_sec: Spread,
    decode_tokens_per_sec: Spread,
}

/// `name: N tokens X tok/s`, with the spread of several runs.
fn speed_line(name: &str, tokens: usize, speed: &Spread, runs: usize, suffix: &str) -> String {
    let spread = if runs > 1 { format!(" (median of {runs} runs; min {:.2}, max {:.2})", speed.min, speed.max) } else { String::new() };
    format!("  {name:<8} {tokens:>5} tokens {:>9.2} tok/s{suffix}{spread}", speed.median)
}

pub fn bench(a: BenchArgs) -> Result<()> {
    let out = Report { json: a.json };
    if !a.no_kernels {
        let what = format!("kernel benchmarks of --dim {}", a.dim);
        MemoryBudget::detect().check(kernel_bytes(a.dim).unwrap_or(u64::MAX), &what)?;
        kernels(a.dim, out);
        if a.train {
            train_kernels(a.dim, out);
        }
    }
    let (model, tokenizer) = match &a.model {
        Some(p) => {
            let loaded = load_model(p, &LoadOptions { adapter: a.adapter.clone(), ..Default::default() })?;
            (loaded.model, loaded.tokenizer)
        }
        None => (random_packed_model(&a.preset)?, None),
    };
    let draft = a.speculation.load_draft(tokenizer.as_ref())?;
    out.line(format_args!("\nmodel: {}", describe(&model)));
    let vocab = model.config().vocab_size as u32;
    let prompt: Vec<u32> = (0..a.prompt_tokens as u32).map(|i| (i * 7919) % vocab).collect();
    let prompt = &prompt[..prompt.len().min(model.config().max_seq_len.saturating_sub(a.gen_tokens).max(1))];
    let sampling = if a.sampled { SamplingConfig { seed: Some(0), ..RolloutConfig::SAMPLING } } else { SamplingConfig::greedy() };
    let cfg = GenerationConfig { max_new_tokens: a.gen_tokens, sampling, ..Default::default() };
    out.line(format_args!("  sampling: {}", describe_sampling(&cfg.sampling)));
    let context = cfg.context_for(prompt.len(), model.config().max_seq_len)?;
    let (mut runs, mut cache_bytes) = (Vec::new(), 0);
    for run in 0..a.repeat {
        let mut gen = a.cache.generator(&model, context)?;
        a.speculation.attach(&mut gen, draft.as_ref(), a.cache.cache_type)?;
        if let Some(line) = describe_speculation(&gen).filter(|_| run == 0) {
            out.line(format_args!("  {line}"));
        }
        let samples = gen.sample_n(prompt, &cfg, a.samples as usize)?;
        runs.push(GenerationStats::total(samples.iter().map(|g| &g.stats)));
        cache_bytes = gen.cache_bytes();
    }
    let spread = |speed: fn(&GenerationStats) -> f64| Spread::of(&runs.iter().map(speed).collect::<Vec<_>>()).expect("one run at least");
    let last = runs.last().expect("one run at least");
    let speeds = Speeds {
        runs: runs.len(),
        prompt_tokens: last.prompt_tokens,
        generated_tokens: last.generated_tokens,
        samples: a.samples,
        prefill_tokens_per_sec: spread(GenerationStats::prefill_tokens_per_sec),
        decode_tokens_per_sec: spread(GenerationStats::decode_tokens_per_sec),
    };
    let together = if a.samples > 1 { format!(" in {} samples", a.samples) } else { String::new() };
    out.line(format_args!("{}", speed_line("prefill:", speeds.prompt_tokens, &speeds.prefill_tokens_per_sec, speeds.runs, "")));
    out.line(format_args!("{}", speed_line("decode:", speeds.generated_tokens, &speeds.decode_tokens_per_sec, speeds.runs, &together)));
    print_draft_stats(last);
    out.line(format_args!("  KV cache: {} ({})", format_bytes(cache_bytes as u64), a.cache.cache_type));
    if a.json {
        println!("{}", serde_json::to_string(&speeds)?);
    }
    Ok(())
}

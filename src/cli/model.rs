//! `trit convert` and `trit info`.

use std::path::PathBuf;

use clap::Args;

use super::common::{describe, load_with_tokenizer};
use trit::dtype::DType;
use trit::io::{
    export_trit, load_model, Checkpoint, ExportOptions, GgufModel, HfModel, LoadOptions, ModelFormat, MtpSidecar, SourceBuilder, TritFile,
};
use trit::memory::format_bytes;
use trit::nn::Module;
use trit::quant::TernaryLayout;
use trit::tokenizer::{AnyTokenizer, Tokenizer};
use trit::{bail, Result, TritError};

#[derive(Args)]
pub struct ConvertArgs {
    /// Source: HuggingFace directory, GGUF file, checkpoint or `.trit` file.
    pub input: PathBuf,
    /// Destination: `*.trit` (packed inference model) or `*.safetensors`
    /// (training checkpoint with latent weights).
    pub output: PathBuf,
    /// Tokenizer to embed.
    #[arg(long)]
    pub tokenizer: Option<PathBuf>,
    /// Storage type of dense tensors in `.trit` output: f16, bf16 or f32.
    #[arg(long, default_value_t = ExportOptions::DEFAULT_DENSE_DTYPE)]
    pub dense_dtype: DType,
    /// Packing of ternary tensors: ternary2 (2 bits, compute layout, CRC-checked)
    /// or ternary3 (3-bit one-hot archival layout with per-bit error detection).
    #[arg(long, default_value_t = TernaryLayout::COMPUTE.dtype())]
    pub ternary_dtype: DType,
    /// Storage of dense token embedding tables (the per-layer one of Gemma 4
    /// E2B/E4B too), output head and multi-token prediction head in `.trit`
    /// output: q8 (8-bit codes, f16 scale per 32 values; half the memory
    /// traffic of f16, recommended for Raspberry Pi) or the --dense-dtype
    /// (default). Ternary heads stay ternary.
    #[arg(long)]
    pub head_dtype: Option<DType>,
    /// Storage of the vision tower's matrices in `.trit` output: q8 halves
    /// its memory and bandwidth (default: the --dense-dtype).
    #[arg(long)]
    pub vision_dtype: Option<DType>,
    /// Leave out the vision tower of a vision-language model (text only).
    #[arg(long)]
    pub no_vision: bool,
    /// Add a multi-token prediction head distributed separately, as the MLX
    /// sidecar of Ternary-Bonsai-2.5-27B (`mtp-v2-head.safetensors`), for
    /// speculative decoding with `--mtp`; its 4-bit matrices are stored as
    /// q8.
    #[arg(long)]
    pub mtp: Option<PathBuf>,
}

pub fn convert(a: ConvertArgs) -> Result<()> {
    let to_trit = a.output.extension().is_some_and(|e| e == "trit");
    let opts = LoadOptions { trainable: !to_trit, latent: !to_trit, lora: None, no_vision: a.no_vision };
    let (mut loaded, tokenizer) = load_with_tokenizer(&a.input, a.tokenizer.as_deref(), &opts)?;
    if let Some(path) = &a.mtp {
        if !to_trit {
            bail!(Config, "--mtp adds a head to `.trit` output only");
        }
        let head = MtpSidecar::open(path)?;
        loaded.model = loaded.model.with_mtp(MtpSidecar::LAYERS, &mut SourceBuilder::new(&head))?;
    }
    println!("loaded {:?} model: {}", loaded.format, describe(&loaded.model));
    if to_trit {
        let ternary_layout = TernaryLayout::from_dtype(a.ternary_dtype)
            .ok_or_else(|| TritError::config(format!("--ternary-dtype must be ternary2 or ternary3, got {}", a.ternary_dtype)))?;
        if a.head_dtype.is_some_and(|d| d != DType::Q8) {
            bail!(Config, "--head-dtype must be q8 (other heads are stored as the --dense-dtype)");
        }
        if a.vision_dtype.is_some_and(|d| d != DType::Q8) {
            bail!(Config, "--vision-dtype must be q8 (otherwise the vision tower is stored as the --dense-dtype)");
        }
        let mut opts = ExportOptions {
            dense_dtype: a.dense_dtype,
            ternary_layout,
            head_dtype: a.head_dtype,
            vision_dtype: a.vision_dtype,
            ..Default::default()
        };
        opts.metadata.insert("source".into(), a.input.display().to_string());
        let s = export_trit(&a.output, &loaded.model, tokenizer.as_ref(), &opts)?;
        println!(
            "wrote {} ({}): {} ternary tensors ({:.2} M weights), {} dense tensors ({:.2} M values)",
            a.output.display(),
            format_bytes(s.file_bytes),
            s.ternary_tensors,
            s.ternary_params as f64 / 1e6,
            s.dense_tensors,
            s.dense_params as f64 / 1e6
        );
    } else {
        if loaded.format == ModelFormat::Trit {
            bail!(Config, "a packed .trit model cannot be turned back into latent weights");
        }
        Checkpoint::save(&a.output, &loaded.model, None, loaded.step, tokenizer.as_ref())?;
        println!("wrote checkpoint {}", a.output.display());
    }
    Ok(())
}

#[derive(Args)]
pub struct InfoArgs {
    /// Model file or directory.
    pub path: PathBuf,
    /// List every tensor.
    #[arg(long)]
    pub tensors: bool,
}

fn print_tokenizer(t: Option<AnyTokenizer>) {
    match t {
        Some(t) => println!("tokenizer: {} ({} tokens, eos = {:?})", t.kind(), t.vocab_size(), t.eos_id()),
        None => println!("tokenizer: none"),
    }
}

pub fn info(a: InfoArgs) -> Result<()> {
    let format = ModelFormat::detect(&a.path)?;
    println!("file: {} ({format:?})", a.path.display());
    match format {
        ModelFormat::Trit => {
            let f = TritFile::open(&a.path)?;
            println!("size: {} — all tensors passed CRC-32 and packed-code validation", format_bytes(f.file_size() as u64));
            println!("config: {}", serde_json::to_string_pretty(f.config())?);
            print_tokenizer(f.tokenizer()?);
            for (k, v) in f.metadata() {
                println!("meta.{k} = {v}");
            }
            if a.tensors {
                for (name, r) in f.tensors() {
                    let scale = r.scale.map(|s| format!(" scale={s:.5}")).unwrap_or_default();
                    println!("  {name:<48} {:<9} {:?} {}{scale}", format!("{:?}", r.dtype), r.shape, format_bytes(r.nbytes));
                }
            }
        }
        ModelFormat::Checkpoint => {
            let c = Checkpoint::open(&a.path)?;
            println!("step: {}", c.step());
            println!("config: {}", serde_json::to_string_pretty(c.config())?);
            print_tokenizer(c.tokenizer()?);
            println!("optimizer state: {}", if c.optimizer_state()?.is_some() { "yes" } else { "no" });
            if a.tensors {
                for (name, t) in c.model_state()? {
                    println!("  {name:<48} {}", t.shape());
                }
            }
        }
        ModelFormat::Gguf => {
            let g = GgufModel::open(&a.path)?;
            println!("tensors: {}", g.tensor_count());
            println!("mapped config: {}", serde_json::to_string_pretty(g.config())?);
        }
        ModelFormat::HuggingFace => {
            let h = HfModel::open(&a.path)?;
            println!("shards: {}", h.num_shards());
            println!("mapped config: {}", serde_json::to_string_pretty(h.config())?);
        }
    }
    let loaded = load_model(&a.path, &LoadOptions::default())?;
    println!("model: {}", describe(&loaded.model));
    println!("buffers: {} packed tensors", loaded.model.named_buffers().len());
    Ok(())
}

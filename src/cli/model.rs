//! `trit convert` and `trit info`.

use std::path::{Path, PathBuf};

use clap::Args;

use super::common::describe;
use super::parse::dtype_with;
use trit::dtype::DType;
use trit::io::{
    export_trit, load_model, load_with_tokenizer, Checkpoint, ExportOptions, GgufModel, HfModel, LoadOptions, ModelFormat, MtpSidecar,
    SourceBuilder, TritFile,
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
    /// (training checkpoint with latent weights; not from a `.trit` or GGUF
    /// source).
    pub output: PathBuf,
    /// Tokenizer to embed: a tokenizer JSON or a model whose tokenizer to copy.
    #[arg(long)]
    pub tokenizer: Option<PathBuf>,
    /// Storage type of dense tensors in `.trit` output: f16, bf16 or f32
    /// (8-bit embeddings and output head: --head-dtype q8).
    #[arg(long, default_value_t = ExportOptions::DEFAULT_DENSE_DTYPE, value_parser = dense_dtype)]
    pub dense_dtype: DType,
    /// Packing of ternary tensors: ternary2 (2 bits, compute layout, CRC-checked)
    /// or ternary3 (3-bit one-hot archival layout with per-bit error detection).
    #[arg(long, default_value_t = TernaryLayout::COMPUTE, value_parser = ternary_layout)]
    pub ternary_dtype: TernaryLayout,
    /// Storage of dense token embedding tables (the per-layer one of Gemma 4
    /// E2B/E4B too), output head and multi-token prediction head in `.trit`
    /// output: q8 (8-bit codes, f16 scale per 32 values; half the memory
    /// traffic of f16, recommended for Raspberry Pi) or the --dense-dtype
    /// (default). Ternary heads stay ternary.
    #[arg(long, value_parser = q8_only)]
    pub head_dtype: Option<DType>,
    /// Storage of the vision tower's matrices in `.trit` output: q8 halves
    /// its memory and bandwidth (default: the --dense-dtype).
    #[arg(long, value_parser = q8_only)]
    pub vision_dtype: Option<DType>,
    /// Leave out the vision tower of a vision-language model (text only).
    #[arg(long)]
    pub no_vision: bool,
    /// Apply a LoRA adapter (`trit finetune --adapter-out`) trained on the
    /// source, or on a lossless conversion of it, and store it in the
    /// output.
    #[arg(long)]
    pub adapter: Option<PathBuf>,
    /// Add a multi-token prediction head distributed separately, as the MLX
    /// sidecar of Ternary-Bonsai-2.5-27B (`mtp-v2-head.safetensors`), for
    /// speculative decoding with `--mtp`; its 4-bit matrices are stored as
    /// q8.
    #[arg(long)]
    pub mtp: Option<PathBuf>,
}

fn dense_dtype(s: &str) -> Result<DType> {
    dtype_with(s, ExportOptions::check_dense_dtype)
}

fn q8_only(s: &str) -> Result<DType> {
    dtype_with(s, |d| match d {
        DType::Q8 => Ok(()),
        _ => Err(TritError::config("only q8 is accepted (without the flag these tensors are stored as the --dense-dtype)")),
    })
}

fn ternary_layout(s: &str) -> Result<TernaryLayout> {
    let dtype: DType = s.parse()?;
    TernaryLayout::from_dtype(dtype)
        .ok_or_else(|| TritError::config(format!("ternary tensors are stored as ternary2 or ternary3, not {dtype}")))
}

impl ConvertArgs {
    /// Whether the output is a `.trit` model rather than a checkpoint,
    /// refusing conversions that cannot be written before the (slow) load.
    pub(super) fn to_trit(&self) -> Result<bool> {
        let out = self.output.display();
        let to_trit = match self.output.extension().and_then(|e| e.to_str()) {
            Some("trit") => true,
            Some("safetensors") => false,
            _ => bail!(
                Config,
                "cannot write {out}: the output must be a `.trit` model or a `.safetensors` checkpoint (there is no GGUF export)"
            ),
        };
        let dir = self.output.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
        if !dir.is_dir() {
            bail!(Config, "cannot write {out}: directory {} does not exist", dir.display());
        }
        self.check_output_is_not_read()?;
        if !to_trit {
            let input = self.input.display();
            match ModelFormat::detect(&self.input)? {
                ModelFormat::Trit => {
                    bail!(Config, "{input}: a packed .trit model cannot be turned back into latent weights (convert it to `.trit` only)")
                }
                // `GgufModel` packs every projection, whatever its type.
                ModelFormat::Gguf => {
                    bail!(
                        Config,
                        "{input}: the projections of a GGUF model load packed, not as latent weights (convert it to `.trit` only)"
                    )
                }
                ModelFormat::Checkpoint | ModelFormat::HuggingFace => {}
            }
            if self.mtp.is_some() {
                bail!(Config, "--mtp adds a head to `.trit` output only");
            }
        }
        Ok(to_trit)
    }

    /// Fails when the output is a file the conversion reads (the input,
    /// `--tokenizer`, `--adapter` or `--mtp`, or a weight file of an input
    /// directory, the only files there an output can be named as), whatever
    /// the path it is named by: writing it would destroy the source, such as
    /// the optimizer state of a checkpoint. Files are compared resolved, as
    /// the weights of a downloaded model are often links into a cache.
    fn check_output_is_not_read(&self) -> Result<()> {
        // A file that does not exist yet is none of the inputs.
        let Ok(out) = self.output.canonicalize() else { return Ok(()) };
        let inputs = [
            ("the input", Some(&self.input)),
            ("--tokenizer", self.tokenizer.as_ref()),
            ("--adapter", self.adapter.as_ref()),
            ("--mtp", self.mtp.as_ref()),
        ];
        for (name, path) in inputs.into_iter().filter_map(|(n, p)| Some((n, p?))) {
            let is_out = |read: &Path| read.canonicalize().is_ok_and(|read| read == out);
            let shard = path.is_dir() && HfModel::shard_paths(path)?.iter().any(|shard| is_out(shard));
            if shard || is_out(path) {
                bail!(
                    Config,
                    "cannot write {}: it is {}{name} ({}), which the conversion reads; choose another output",
                    self.output.display(),
                    if shard { "a weight file of " } else { "" },
                    path.display()
                );
            }
        }
        Ok(())
    }
}

pub fn convert(a: ConvertArgs) -> Result<()> {
    let to_trit = a.to_trit()?;
    let opts =
        LoadOptions { trainable: !to_trit, latent: !to_trit, adapter: a.adapter.clone(), no_vision: a.no_vision, ..Default::default() };
    let (mut loaded, tokenizer) = load_with_tokenizer(&a.input, a.tokenizer.as_deref(), &opts)?;
    if let Some(path) = &a.mtp {
        let head = MtpSidecar::open(path)?;
        loaded.model = loaded.model.with_mtp(MtpSidecar::LAYERS, &mut SourceBuilder::new(&head))?;
    }
    println!("loaded {:?} model: {}", loaded.format, describe(&loaded.model));
    if to_trit {
        let mut opts = ExportOptions {
            dense_dtype: a.dense_dtype,
            ternary_layout: a.ternary_dtype,
            head_dtype: a.head_dtype,
            vision_dtype: a.vision_dtype,
            ..Default::default()
        };
        // A `.trit` input keeps the source it was converted from.
        opts.metadata = loaded.metadata.clone();
        opts.metadata.entry("source".into()).or_insert_with(|| a.input.display().to_string());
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
        Checkpoint::save(&a.output, &loaded.model, None, loaded.step, tokenizer.as_ref())?;
        println!("wrote checkpoint {}", a.output.display());
    }
    Ok(())
}

#[derive(Args)]
pub struct InfoArgs {
    /// Model: `.trit`, GGUF or checkpoint file, or HuggingFace directory.
    pub path: PathBuf,
    /// List every tensor.
    #[arg(long)]
    pub tensors: bool,
}

fn print_tokenizer(t: Result<Option<AnyTokenizer>>) {
    match t {
        Ok(Some(t)) => println!("tokenizer: {} ({} tokens, eos = {:?})", t.kind(), t.vocab_size(), t.eos_id()),
        Ok(None) => println!("tokenizer: none"),
        Err(e) => println!("tokenizer: unusable ({e})"),
    }
}

/// One line of `--tensors`.
fn print_tensor(name: &str, dtype: &str, shape: &[usize], nbytes: Option<u64>, extra: &str) {
    let size = nbytes.map_or_else(|| "?".into(), format_bytes);
    println!("  {name:<48} {dtype:<9} {shape:?} {size}{extra}");
}

pub fn info(a: InfoArgs) -> Result<()> {
    let format = ModelFormat::detect(&a.path)?;
    println!("file: {} ({format:?})", a.path.display());
    let entries = match format {
        ModelFormat::Trit => {
            let f = TritFile::open(&a.path)?;
            println!("size: {} — all tensors passed CRC-32 and packed-code validation", format_bytes(f.file_size() as u64));
            println!("config: {}", serde_json::to_string_pretty(f.config())?);
            print_tokenizer(f.tokenizer());
            for (k, v) in f.metadata() {
                println!("meta.{k} = {v}");
            }
            if a.tensors {
                for (name, r) in f.tensors() {
                    let scale = r.scale.map(|s| format!(" scale={s:.5}")).unwrap_or_default();
                    print_tensor(name, &format!("{:?}", r.dtype), &r.shape, Some(r.nbytes), &scale);
                }
            }
            Vec::new()
        }
        ModelFormat::Checkpoint => {
            let c = Checkpoint::open(&a.path)?;
            println!("step: {}", c.step());
            println!("config: {}", serde_json::to_string_pretty(c.config())?);
            print_tokenizer(c.tokenizer());
            println!("optimizer state: {}", if c.optimizer_state()?.is_some() { "yes" } else { "no" });
            if a.tensors {
                for (name, t) in c.model_state()? {
                    println!("  {name:<48} {}", t.shape());
                }
            }
            if c.is_partial() {
                // Adapters alone build no model to describe.
                println!("contents: LoRA adapters only (continue with `trit finetune -m <base model> --resume`)");
                return Ok(());
            }
            Vec::new()
        }
        ModelFormat::Gguf => {
            let g = GgufModel::open(&a.path)?;
            println!("tensors: {}", g.tensor_count());
            println!("mapped config: {}", serde_json::to_string_pretty(g.config())?);
            print_tokenizer(g.tokenizer());
            g.tensor_entries()
        }
        ModelFormat::HuggingFace => {
            let h = HfModel::open(&a.path)?;
            println!("shards: {}", h.num_shards());
            println!("mapped config: {}", serde_json::to_string_pretty(h.config())?);
            print_tokenizer(h.tokenizer());
            h.tensor_entries()
        }
    };
    if a.tensors {
        for e in entries {
            print_tensor(&e.name, &e.dtype, &e.shape, e.nbytes, "");
        }
    }
    let loaded = load_model(&a.path, &LoadOptions::default())?;
    println!("model: {}", describe(&loaded.model));
    println!("buffers: {} packed tensors", loaded.model.named_buffers().len());
    Ok(())
}

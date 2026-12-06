//! Memory-mapped GGUF import (llama.cpp's GGML Universal Format).
//!
//! The reader is deliberately a [`TensorSource`], not a separate model loader:
//! projections are dequantised row-by-row and packed straight into trit's 2-bit
//! layout, so conversion never materialises a whole fp32 model in memory.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::TensorSource;
use crate::dtype::{DType, Half};
use crate::models::TransformerConfig;
use crate::nn::RopeScaling;
use crate::quant::{HalfMatrix, PackedTernary, TernaryLayout};
use crate::storage::{ByteStorage, MappedFile};
use crate::tensor::Tensor;
use crate::tokenizer::AnyTokenizer;
use crate::{bail, Result, TritError};

pub const MAGIC: [u8; 4] = *b"GGUF";
const DEFAULT_ALIGNMENT: usize = 32;
const MAX_IMPORTED_CONTEXT: usize = 32768;

#[derive(Debug, Clone)]
enum MetaValue {
    U64(u64),
    I64(i64),
    F64(f64),
    #[allow(dead_code)]
    Bool(bool),
    Str(String),
    Array(Vec<MetaValue>),
}

impl MetaValue {
    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U64(x) => Some(*x),
            Self::I64(x) if *x >= 0 => Some(*x as u64),
            Self::Array(a) => a.first().and_then(Self::as_u64),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::U64(x) => Some(*x as f64),
            Self::I64(x) => Some(*x as f64),
            Self::F64(x) => Some(*x),
            Self::Array(a) => a.first().and_then(Self::as_f64),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or_else(|| TritError::format("GGUF offset overflow"))?;
        let out = self.bytes.get(self.pos..end).ok_or_else(|| TritError::format("truncated GGUF file"))?;
        self.pos = end;
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().expect("2 bytes")))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8 bytes")))
    }

    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u64()? as usize;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|e| TritError::format(format!("invalid UTF-8 string in GGUF: {e}")))
    }

    fn value(&mut self, ty: u32) -> Result<MetaValue> {
        Ok(match ty {
            0 => MetaValue::U64(self.u8()? as u64),
            1 => MetaValue::I64(self.u8()? as i8 as i64),
            2 => MetaValue::U64(self.u16()? as u64),
            3 => MetaValue::I64(self.u16()? as i16 as i64),
            4 => MetaValue::U64(self.u32()? as u64),
            5 => MetaValue::I64(self.u32()? as i32 as i64),
            6 => MetaValue::F64(self.f32()? as f64),
            7 => MetaValue::Bool(self.u8()? != 0),
            8 => MetaValue::Str(self.string()?),
            9 => {
                let item_ty = self.u32()?;
                let len = self.u64()? as usize;
                let mut items = Vec::with_capacity(len.min(1024));
                for _ in 0..len {
                    items.push(self.value(item_ty)?);
                }
                MetaValue::Array(items)
            }
            10 => MetaValue::U64(self.u64()?),
            11 => MetaValue::I64(self.u64()? as i64),
            12 => MetaValue::F64(self.f64()?),
            other => bail!(Format, "unsupported GGUF metadata type {other}"),
        })
    }
}

#[derive(Debug, Clone)]
struct TensorInfo {
    /// GGML dimensions (`ne[0]` is contiguous); matrices are exposed reversed.
    dims: Vec<usize>,
    ty: u32,
    offset: usize,
}

impl TensorInfo {
    fn matrix_shape(&self) -> Result<(usize, usize)> {
        match self.dims[..] {
            [cols] => Ok((1, cols)),
            [cols, rows] => Ok((rows, cols)),
            ref d => bail!(Format, "GGUF tensors with shape {d:?} are not supported for language-model weights"),
        }
    }

    /// `(experts, rows per expert, columns)` of a fused expert tensor (`ffn_*_exps`).
    fn expert_shape(&self) -> Result<(usize, usize, usize)> {
        match self.dims[..] {
            [cols, rows, experts] => Ok((experts, rows, cols)),
            ref d => bail!(Format, "GGUF expert tensor shape {d:?} is not [cols, rows, experts]"),
        }
    }

    /// Bytes of one row of `cols` values in this tensor's encoding.
    fn encoded_row_bytes(&self, cols: usize) -> Result<usize> {
        let (bs, ts, _) = type_spec(self.ty).ok_or_else(|| TritError::format(format!("unknown GGUF type {}", self.ty)))?;
        if cols % bs != 0 {
            bail!(Format, "GGUF tensor width {cols} is not a multiple of block size {bs}");
        }
        Ok(cols / bs * ts)
    }

    /// A view restricted to expert `e` of a fused `ffn_*_exps` tensor: the
    /// experts are contiguous, so the slice is the same encoding starting at
    /// a row-aligned offset with the third dimension collapsed.
    fn expert_view(&self, e: usize) -> Result<Self> {
        let (experts, rows, cols) = self.expert_shape()?;
        if e >= experts {
            bail!(Format, "expert {e} of {experts} is out of range");
        }
        let stride = rows * self.encoded_row_bytes(cols)?;
        Ok(Self { dims: vec![cols, rows], ty: self.ty, offset: self.offset + e * stride })
    }
}

/// `(values per block, bytes per block, mnemonic)` of a GGUF tensor type.
fn type_spec(ty: u32) -> Option<(usize, usize, &'static str)> {
    Some(match ty {
        0 => (1, 4, "f32"),
        1 => (1, 2, "f16"),
        2 => (32, 18, "q4_0"),
        3 => (32, 20, "q4_1"),
        6 => (32, 22, "q5_0"),
        7 => (32, 24, "q5_1"),
        8 => (32, 34, "q8_0"),
        9 => (32, 36, "q8_1"),
        20 => (32, 18, "iq4_nl"),
        10 => (256, 84, "q2_k"),
        11 => (256, 110, "q3_k"),
        12 => (256, 144, "q4_k"),
        13 => (256, 176, "q5_k"),
        14 => (256, 210, "q6_k"),
        30 => (1, 2, "bf16"),
        34 => (256, 54, "tq1_0"),
        35 => (256, 66, "tq2_0"),
        _ => return None,
    })
}

fn type_supported(ty: u32) -> bool {
    type_spec(ty).is_some()
}

fn type_name(ty: u32) -> &'static str {
    type_spec(ty).map(|(_, _, n)| n).unwrap_or("unknown")
}

/// A memory-mapped GGUF file exposing LLaMA-family weights as a tensor source.
pub struct GgufModel {
    file: MappedFile,
    path: PathBuf,
    metadata: BTreeMap<String, MetaValue>,
    tensors: BTreeMap<String, TensorInfo>,
    data_start: usize,
    config: TransformerConfig,
    arch: String,
}

impl GgufModel {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = MappedFile::open(&path)?;
        let mut c = Cursor::new(file.bytes());
        if c.take(4)? != MAGIC {
            return Err(file.error("not a GGUF file"));
        }
        let version = c.u32()?;
        if !(2..=3).contains(&version) {
            return Err(file.error(format!("unsupported GGUF version {version}")));
        }
        let tensor_count = c.u64()? as usize;
        let kv_count = c.u64()? as usize;
        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count {
            let key = c.string()?;
            let ty = c.u32()?;
            metadata.insert(key, c.value(ty)?);
        }
        let mut tensors = BTreeMap::new();
        for _ in 0..tensor_count {
            let name = c.string()?;
            let nd = c.u32()? as usize;
            if nd == 0 || nd > 4 {
                return Err(file.error(format!("tensor '{name}' has invalid rank {nd}")));
            }
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(c.u64()? as usize);
            }
            let ty = c.u32()?;
            let offset = c.u64()? as usize;
            tensors.insert(name, TensorInfo { dims, ty, offset });
        }
        let alignment = metadata.get("general.alignment").and_then(MetaValue::as_u64).map_or(DEFAULT_ALIGNMENT, |x| x as usize);
        if alignment == 0 || alignment > 4096 {
            return Err(file.error(format!("invalid GGUF alignment {alignment}")));
        }
        let data_start = c.pos.next_multiple_of(alignment);
        let mut model = Self { file, path, metadata, tensors, data_start, config: TransformerConfig::DEFAULTS, arch: String::new() };
        model.validate_tensors()?;
        model.arch = model.metadata.get("general.architecture").and_then(MetaValue::as_str).unwrap_or_default().to_ascii_lowercase();
        model.config = model.read_config()?;
        Ok(model)
    }

    fn validate_tensors(&self) -> Result<()> {
        for (name, t) in &self.tensors {
            let (rows, cols) = match t.matrix_shape() {
                Ok(s) => s,
                Err(_) => continue,
            };
            let (bs, ts, ty) = type_spec(t.ty).ok_or_else(|| self.file.error(format!("tensor '{name}' uses unsupported type {} ({}); supported: f32/f16/bf16, q4_0/q4_1/q5_0/q5_1/q8_0/q2_k..q6_k, tq1_0/tq2_0", t.ty, type_name(t.ty))))?;
            if cols % bs != 0 {
                return Err(self.file.error(format!("tensor '{name}' ({ty}) has {cols} columns, not a multiple of block size {bs}")));
            }
            let end = (cols / bs)
                .checked_mul(ts)
                .and_then(|x| x.checked_mul(rows))
                .and_then(|x| x.checked_add(t.offset))
                .and_then(|x| x.checked_add(self.data_start));
            if end.is_none_or(|x| x > self.file.len()) {
                return Err(self.file.error(format!("tensor '{name}' is out of bounds")));
            }
        }
        Ok(())
    }

    /// The embedded tokenizer, if the file carries one: byte-level BPE parts
    /// under `tokenizer.ggml.*` reassembled into the HuggingFace tokenizer
    /// representation, so conversion needs no `--tokenizer` flag.
    pub fn tokenizer(&self) -> Result<Option<AnyTokenizer>> {
        // Tokenizer keys are global (`tokenizer.ggml.*`), not arch-prefixed.
        let gmeta = |key: &str| self.metadata.get(key);
        let strs = |key: &str| -> Option<Vec<String>> {
            match gmeta(key)? {
                MetaValue::Array(a) => a
                    .iter()
                    .map(|v| match v {
                        MetaValue::Str(s) => Some(s.clone()),
                        _ => None,
                    })
                    .collect::<Option<Vec<_>>>(),
                _ => None,
            }
        };
        let Some(tokens) = strs("tokenizer.ggml.tokens") else { return Ok(None) };
        let merges = strs("tokenizer.ggml.merges").unwrap_or_default();
        // llama.cpp token types: 3 = control, 4 = user-defined — both behave as
        // added tokens; bytes (6) and normal pieces stay inside the BPE model.
        let types: Vec<u64> = match gmeta("tokenizer.ggml.token_type") {
            Some(MetaValue::Array(a)) => a.iter().filter_map(MetaValue::as_u64).collect(),
            _ => Vec::new(),
        };
        let added: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|(i, _)| types.get(*i).is_some_and(|t| *t == 3 || *t == 4))
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let pre = gmeta("tokenizer.ggml.pre").and_then(MetaValue::as_str).unwrap_or("gpt2");
        let pattern = match pre {
            // The DeepSeek chain (newline isolation, unicode-class splits,
            // contractions) — identical to what the HF tokenizer.json encodes.
            "deepseek-llm" | "deepseek-v3" | "deepseek-v2" => crate::tokenizer::Pattern::DeepSeek,
            "gpt2" | "llama-bpe" | "qwen2" | "refact" | "dbrx" | "jina-v2-en" | "bloom" => crate::tokenizer::Pattern::Gpt2,
            other => bail!(Config, "GGUF tokenizer pre-tokeniser '{other}' is not supported; pass --tokenizer"),
        };
        let eos = gmeta("tokenizer.ggml.eos_token_id").and_then(MetaValue::as_u64).map(|x| x as u32);
        Ok(Some(AnyTokenizer::Hf(crate::tokenizer::HfBpeTokenizer::from_parts(tokens, &merges, added, pattern, eos)?)))
    }

    fn meta(&self, suffix: &str) -> Option<&MetaValue> {
        self.metadata.get(&format!("{}.{suffix}", self.arch))
    }

    fn need_u64(&self, suffix: &str) -> Result<usize> {
        self.meta(suffix)
            .and_then(MetaValue::as_u64)
            .map(|x| x as usize)
            .ok_or_else(|| self.file.error(format!("missing metadata {}.{suffix}", self.arch)))
    }

    fn opt_u64(&self, suffix: &str) -> Option<usize> {
        self.meta(suffix).and_then(MetaValue::as_u64).map(|x| x as usize)
    }

    fn opt_f64(&self, suffix: &str) -> Option<f64> {
        self.meta(suffix).and_then(MetaValue::as_f64)
    }

    /// A bool array metadata entry (`indexer.types` of GLM-5.2/5.3 GGUF).
    fn opt_bools(&self, suffix: &str) -> Option<Vec<bool>> {
        match self.meta(suffix)? {
            MetaValue::Array(items) => items
                .iter()
                .map(|v| match v {
                    MetaValue::Bool(b) => Some(*b),
                    MetaValue::U64(x) => Some(*x != 0),
                    _ => None,
                })
                .collect(),
            _ => None,
        }
    }

    fn read_config(&self) -> Result<TransformerConfig> {
        const MLA_ARCHS: &[&str] = &["deepseek2", "deepseek32", "glm4moe"];
        if !matches!(
            self.arch.as_str(),
            "llama" | "mistral" | "qwen2" | "qwen3" | "bitnet" | "glm4" | "glm4moe" | "deepseek2" | "deepseek32"
        ) {
            bail!(Config, "GGUF architecture '{}' is not supported yet (supported: llama, mistral, qwen2, qwen3, bitnet, glm4, glm4moe, deepseek2, deepseek32)", self.arch);
        }
        let moe_arch = self.opt_u64("expert_count").is_some_and(|n| n > 0);
        let mla_arch = MLA_ARCHS.contains(&self.arch.as_str());
        let hidden = self.need_u64("embedding_length")?;
        let heads = self.need_u64("attention.head_count")?;
        let kv_heads = self.opt_u64("attention.head_count_kv").unwrap_or(heads);
        let head_dim = self
            .opt_u64("attention.key_length")
            .or_else(|| (self.arch == "llama" || self.arch == "mistral").then(|| self.opt_u64("rope.dimension_count")).flatten())
            .unwrap_or_else(|| TransformerConfig::default_head_dim(hidden, heads));
        let vocab = self
            .opt_u64("vocab_size")
            .or_else(|| self.tensors.get("token_embd.weight").and_then(|t| t.matrix_shape().ok()).map(|(rows, _)| rows))
            .ok_or_else(|| self.file.error("missing vocabulary size"))?;
        let rope_scaling = match self.meta("rope.scaling.type").and_then(MetaValue::as_str) {
            None | Some("none" | "default") => None,
            // llama.cpp writes YaRN as scaling factor + original context length,
            // with attention_factor / beta_fast / beta_slow when non-default.
            Some("yarn") => {
                let original = self
                    .opt_u64("rope.scaling.original_context_length")
                    .ok_or_else(|| self.file.error("YaRN scaling needs rope.scaling.original_context_length"))?;
                let factor = self.meta("rope.scaling.factor").and_then(MetaValue::as_f64).map(|f| f as f32).unwrap_or(1.0);
                let RopeScaling::Yarn { mut attention_factor, .. } = RopeScaling::yarn(factor, original as usize);
                // llama.cpp stores the multiplier already scaled by 0.1, so the
                // DeepSeek attention factor is multiplier·ln(factor)+1 directly.
                let mscale = |m: f32| if factor <= 1.0 { 1.0 } else { m * factor.ln() + 1.0 };
                if let Some(a) = self.meta("rope.scaling.attn_factor").and_then(MetaValue::as_f64).map(|f| f as f32) {
                    attention_factor = a;
                } else if let Some(log) =
                    self.meta("rope.scaling.yarn_log_multiplier").and_then(MetaValue::as_f64).map(|f| f as f32).filter(|&m| m != 0.0)
                {
                    attention_factor = mscale(log);
                }
                Some(RopeScaling::Yarn {
                    factor,
                    original_max_positions: original as usize,
                    beta_fast: self.meta("rope.scaling.beta_fast").and_then(MetaValue::as_f64).map(|f| f as f32).unwrap_or(32.0),
                    beta_slow: self.meta("rope.scaling.beta_slow").and_then(MetaValue::as_f64).map(|f| f as f32).unwrap_or(1.0),
                    attention_factor,
                    truncate: true,
                })
            }
            Some(other) => bail!(Config, "GGUF RoPE scaling '{other}' is not supported"),
        };
        let rope_dim = self.opt_u64("rope.dimension_count").unwrap_or(head_dim);
        let cfg = TransformerConfig {
            vocab_size: vocab,
            hidden_size: hidden,
            intermediate_size: self.need_u64("feed_forward_length")?,
            num_layers: self.need_u64("block_count")?,
            num_heads: heads,
            num_kv_heads: kv_heads,
            head_dim,
            max_seq_len: self.need_u64("context_length")?.min(MAX_IMPORTED_CONTEXT),
            rope_theta: self.opt_f64("rope.freq_base").map_or(TransformerConfig::DEFAULTS.rope_theta, |x| x as f32),
            norm_eps: self.opt_f64("attention.layer_norm_rms_epsilon").map_or(TransformerConfig::DEFAULTS.norm_eps, |x| x as f32),
            qk_norm: self.arch == "qwen3",
            activation_blocks: self.arch != "bitnet",
            rotary_fraction: (rope_dim as f32 / head_dim.max(1) as f32).min(1.0),
            rope_scaling,
            tie_embeddings: !self.tensors.contains_key("output.weight"),
            mla: if mla_arch {
                let kv_lora = self.need_u64("attention.kv_lora_rank")?;
                // The rotary share of the compressed projection is what remains
                // after the latent rows: derivable from the tensor shape itself,
                // which never lies about what the writer stored.
                let rope_dim = self
                    .tensors
                    .get("blk.0.attn_kv_a_mqa.weight")
                    .and_then(|t| t.matrix_shape().ok())
                    .map(|(rows, _)| rows - kv_lora)
                    .or_else(|| self.opt_u64("attention.rope_head_dim"))
                    .ok_or_else(|| self.file.error("missing MLA rotary head width"))?;
                let key_length = self.need_u64("attention.key_length")?;
                Some(crate::models::MlaConfig {
                    q_lora_rank: self.opt_u64("attention.q_lora_rank").unwrap_or(0),
                    kv_lora_rank: kv_lora,
                    qk_nope_head_dim: key_length - rope_dim,
                    qk_rope_head_dim: rope_dim,
                    v_head_dim: self.opt_u64("attention.value_length").unwrap_or(key_length - rope_dim),
                })
            } else {
                None
            },
            indexer_types: self.opt_bools("attention.indexer.types"),
            indexer: self.opt_u64("attention.indexer.top_k").map(|topk| crate::models::IndexerConfig {
                heads: self.opt_u64("attention.indexer.head_count").expect("indexer head count") as usize,
                head_dim: self.opt_u64("attention.indexer.key_length").expect("indexer key length") as usize,
                topk: topk as usize,
            }),
            moe: if moe_arch {
                use crate::models::{MoeConfig, Routing};
                let sigmoid = self.opt_u64("expert_gating_func").is_some_and(|g| g == 2);
                let shared = self.opt_u64("expert_shared_feed_forward_length").unwrap_or_else(|| {
                    self.opt_u64("expert_shared_count").unwrap_or(0) * self.opt_u64("expert_feed_forward_length").unwrap_or(0)
                });
                Some(MoeConfig {
                    num_experts: self.need_u64("expert_count")?,
                    experts_per_token: self.need_u64("expert_used_count")?,
                    expert_intermediate_size: self.need_u64("expert_feed_forward_length")?,
                    dense_layers: self.opt_u64("leading_dense_block_count").unwrap_or(0),
                    shared_intermediate_size: shared,
                    routing: if sigmoid { Routing::Sigmoid } else { Routing::Softmax },
                    normalize_weights: self.opt_u64("expert_weights_norm").is_some_and(|n| n != 0),
                    routed_scaling_factor: self.opt_f64("expert_weights_scale").map_or(1.0, |x| x as f32),
                    n_group: self.opt_u64("expert_group_count").unwrap_or(0) as usize,
                    topk_group: self.opt_u64("expert_group_used_count").unwrap_or(0) as usize,
                })
            } else {
                None
            },
            ..TransformerConfig::DEFAULTS
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Names of the raw GGUF tensors, for diagnostics.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// GGUF tensor for a trit parameter name, with fused expert tensors
    /// resolved down to the rows of their expert.
    fn locate_name(&self, name: &str) -> Option<(String, Option<usize>)> {
        // `layers.N.mlp.experts.E.<part>_proj.weight` fuses into `blk.N.ffn_<part>_exps.weight`.
        if let Some((pre, post)) = name.split_once(".mlp.experts.") {
            let (expert, part) = post.split_once('.')?;
            let layer = pre.strip_prefix("layers.")?;
            let leaf = match part {
                "gate_proj.weight" => "ffn_gate_exps.weight",
                "up_proj.weight" => "ffn_up_exps.weight",
                "down_proj.weight" => "ffn_down_exps.weight",
                _ => return None,
            };
            return Some((format!("blk.{layer}.{leaf}"), expert.parse().ok()));
        }
        Self::gguf_name(name).map(|n| (n, None))
    }

    /// GGUF tensor name for a trit parameter name.
    fn gguf_name(name: &str) -> Option<String> {
        if name == "embed_tokens.weight" {
            return Some("token_embd.weight".into());
        }
        if name == "norm.weight" {
            return Some("output_norm.weight".into());
        }
        if name == "lm_head.weight" {
            return Some("output.weight".into());
        }
        let rest = name.strip_prefix("layers.")?;
        let (layer, rest) = rest.split_once('.')?;
        let leaf = match rest {
            "input_layernorm.weight" => "attn_norm.weight",
            "post_attention_layernorm.weight" => "ffn_norm.weight",
            "self_attn.q_proj.weight" => "attn_q.weight",
            "self_attn.k_proj.weight" => "attn_k.weight",
            "self_attn.v_proj.weight" => "attn_v.weight",
            "self_attn.o_proj.weight" => "attn_output.weight",
            "self_attn.q_proj.bias" => "attn_q.bias",
            "self_attn.k_proj.bias" => "attn_k.bias",
            "self_attn.v_proj.bias" => "attn_v.bias",
            "self_attn.q_norm.weight" => "attn_q_norm.weight",
            "self_attn.k_norm.weight" => "attn_k_norm.weight",
            "mlp.gate_proj.weight" => "ffn_gate.weight",
            "mlp.up_proj.weight" => "ffn_up.weight",
            "mlp.down_proj.weight" => "ffn_down.weight",
            // Multi-head latent attention (llama.cpp deepseek2/glm4moe naming).
            "self_attn.q_a_proj.weight" => "attn_q_a.weight",
            "self_attn.q_a_layernorm.weight" => "attn_q_a_norm.weight",
            "self_attn.q_b_proj.weight" => "attn_q_b.weight",
            "self_attn.kv_a_proj_with_mqa.weight" => "attn_kv_a_mqa.weight",
            "self_attn.kv_a_layernorm.weight" => "attn_kv_a_norm.weight",
            "self_attn.kv_b_proj.weight" => "attn_kv_b.weight",
            // DSA lightning indexer (deepseek32 / glm_dsa naming).
            "self_attn.indexer.wq_b.weight" => "indexer.attn_q_b.weight",
            "self_attn.indexer.wk.weight" => "indexer.attn_k.weight",
            "self_attn.indexer.weights_proj.weight" => "indexer.proj.weight",
            "self_attn.indexer.k_norm.weight" => "indexer.k_norm.weight",
            "self_attn.indexer.k_norm.bias" => "indexer.k_norm.bias",
            // Mixture-of-experts router, correction bias and shared expert.
            "mlp.gate.weight" => "ffn_gate_inp.weight",
            "mlp.gate.e_score_correction_bias" => "exp_probs_b.bias",
            "mlp.shared_experts.gate_proj.weight" => "ffn_gate_shexp.weight",
            "mlp.shared_experts.up_proj.weight" => "ffn_up_shexp.weight",
            "mlp.shared_experts.down_proj.weight" => "ffn_down_shexp.weight",
            _ => return None,
        };
        Some(format!("blk.{layer}.{leaf}"))
    }

    fn locate(&self, name: &str) -> Option<(std::borrow::Cow<'_, TensorInfo>, Option<usize>)> {
        let (gg, expert) = self.locate_name(name)?;
        // The correction bias is `exp_probs_b.bias` in llama.cpp conversions,
        // but some writers store vectors with the `.weight` suffix instead.
        let alt;
        let gg = match self.tensors.get(&gg) {
            Some(_) => gg,
            None => {
                alt = if gg.ends_with(".bias") { gg.replace(".bias", ".weight") } else { gg.replace(".weight", ".bias") };
                alt
            }
        };
        let t = self.tensors.get(&gg)?;
        match expert {
            Some(e) if t.dims.len() == 3 => Some((std::borrow::Cow::Owned(t.expert_view(e).ok()?), None)),
            Some(_) | None => Some((std::borrow::Cow::Borrowed(t), None)),
        }
    }

    fn range(&self, t: &TensorInfo) -> std::ops::Range<usize> {
        let (rows, cols) = t.matrix_shape().expect("validated");
        let (bs, ts, _) = type_spec(t.ty).expect("validated");
        let len = rows * (cols / bs) * ts;
        self.data_start + t.offset..self.data_start + t.offset + len
    }

    fn storage(&self, t: &TensorInfo) -> ByteStorage {
        self.file.storage(self.range(t))
    }

    fn row_bytes(t: &TensorInfo) -> usize {
        let (_, cols) = t.matrix_shape().expect("validated");
        let (bs, ts, _) = type_spec(t.ty).expect("validated");
        cols / bs * ts
    }

    fn dequantize_tensor(&self, t: &TensorInfo) -> Result<Vec<f32>> {
        let (rows, cols) = t.matrix_shape()?;
        if !type_supported(t.ty) {
            bail!(Format, "GGUF type {} ({}) is not supported", t.ty, type_name(t.ty));
        }
        let bytes = self.storage(t);
        let rb = Self::row_bytes(t);
        let mut out = vec![0.0; rows * cols];
        for (r, dst) in out.chunks_exact_mut(cols).enumerate() {
            dequantize_row(t.ty, &bytes[r * rb..(r + 1) * rb], dst)?;
        }
        Ok(out)
    }

    fn dequantize_row(&self, t: &TensorInfo, row: usize, out: &mut [f32]) {
        let bytes = self.storage(t);
        let rb = Self::row_bytes(t);
        dequantize_row(t.ty, &bytes[row * rb..(row + 1) * rb], out).expect("validated GGUF tensor row")
    }
}

impl TensorSource for GgufModel {
    fn describe(&self) -> String {
        format!("GGUF model at {}", self.path.display())
    }

    fn dense(&self, name: &str) -> Option<Result<Tensor>> {
        let (t, _) = self.locate(name)?;
        Some((|| {
            let (rows, cols) = t.matrix_shape()?;
            let values = self.dequantize_tensor(&t)?;
            Tensor::try_from_vec(values, if rows == 1 { vec![cols] } else { vec![rows, cols] })
        })())
    }

    fn half(&self, name: &str) -> Option<Result<HalfMatrix>> {
        let (t, _) = self.locate(name)?;
        let dtype = match t.ty {
            1 => DType::F16,
            30 => DType::BF16,
            _ => return None,
        };
        let (rows, cols) = t.matrix_shape().ok()?;
        (rows > 1).then(|| HalfMatrix::from_storage(self.storage(&t), rows, cols, dtype))
    }

    fn packed(&self, name: &str) -> Option<Result<PackedTernary>> {
        let projection =
            name.contains(".self_attn.") && name.ends_with("_proj.weight") || name.contains(".mlp.") && name.ends_with("_proj.weight");
        if !projection {
            return None;
        }
        let (t, _) = self.locate(name)?;
        let (rows, cols) = t.matrix_shape().ok()?;
        (rows > 1)
            .then(|| PackedTernary::quantize_grouped_rows(rows, cols, TernaryLayout::COMPUTE, |r, out| self.dequantize_row(&t, r, out)))
    }
}

#[inline]
fn h16(bytes: &[u8]) -> f32 {
    crate::dtype::f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// Dequantise one contiguous row of a supported GGUF tensor type.
pub fn dequantize_row(ty: u32, row: &[u8], out: &mut [f32]) -> Result<()> {
    let cols = out.len();
    match ty {
        0 => {
            for (o, b) in out.iter_mut().zip(row.chunks_exact(4)) {
                *o = f32::from_le_bytes(b.try_into().expect("4 bytes"));
            }
        }
        1 | 30 => {
            let half = if ty == 1 { Half::F16 } else { Half::BF16 };
            for (o, b) in out.iter_mut().zip(row.chunks_exact(2)) {
                *o = half.decode(u16::from_le_bytes([b[0], b[1]]));
            }
        }
        2 | 3 | 6 | 7 | 8 | 9 | 20 => dequantize_legacy(ty, row, out)?,
        10 | 11 | 12 | 13 | 14 | 34 | 35 => {
            let (_, block_bytes, _) = type_spec(ty).expect("k-quant");
            for (rb, ob) in row.chunks_exact(block_bytes).zip(out.chunks_exact_mut(256)) {
                dequantize_superblock(ty, rb, ob)?;
            }
        }
        _ => bail!(Format, "GGUF type {ty} ({}) is not supported", type_name(ty)),
    }
    debug_assert_eq!(cols, out.len());
    Ok(())
}

/// Dequantise one 256-value superblock of a K-quant or ternary type.
fn dequantize_superblock(ty: u32, row: &[u8], out: &mut [f32]) -> Result<()> {
    match ty {
        10 => dequantize_q2_k(row, out),
        11 => dequantize_q3_k(row, out),
        12 | 13 => dequantize_q45_k(ty, row, out),
        14 => dequantize_q6_k(row, out),
        34 => dequantize_tq1(row, out),
        35 => dequantize_tq2(row, out),
        _ => unreachable!(),
    }
}

fn dequantize_legacy(ty: u32, row: &[u8], out: &mut [f32]) -> Result<()> {
    for (bi, chunk) in out.chunks_mut(32).enumerate() {
        let block_size = type_spec(ty).expect("legacy type").1;
        let b = &row[bi * block_size..(bi + 1) * block_size];
        match ty {
            2 | 3 | 6 | 7 => {
                let d = h16(&b[0..2]);
                let min = if ty == 3 || ty == 7 { h16(&b[2..4]) } else { 0.0 };
                let base = if ty == 3 || ty == 7 { 4 } else { 2 };
                let (qh, qs) = if ty == 6 || ty == 7 {
                    (Some(u32::from_le_bytes(b[base..base + 4].try_into().expect("qh"))), &b[base + 4..base + 20])
                } else {
                    (None, &b[base..base + 16])
                };
                for j in 0..16 {
                    let (mut x0, mut x1) = ((qs[j] & 0xF) as i32, (qs[j] >> 4) as i32);
                    if let Some(h) = qh {
                        x0 |= (((h >> j) << 4) & 0x10) as i32;
                        x1 |= ((h >> (j + 12)) & 0x10) as i32;
                    }
                    let signed = ty == 2 || ty == 6;
                    let (v0, v1) = if signed {
                        ((x0 - 8 - 8 * i32::from(ty == 6)) as f32 * d, (x1 - 8 - 8 * i32::from(ty == 6)) as f32 * d)
                    } else {
                        (x0 as f32 * d + min, x1 as f32 * d + min)
                    };
                    chunk[j] = v0;
                    chunk[j + 16] = v1;
                }
            }
            8 | 9 => {
                let d = h16(&b[0..2]);
                let qs = if ty == 8 { &b[2..34] } else { &b[4..36] };
                for (o, &q) in chunk.iter_mut().zip(qs) {
                    *o = (q as i8) as f32 * d;
                }
            }
            // Importance-matrix 4-bit non-linear (mixed-quant files use it for
            // down-projections): 4-bit indices into a fixed table, fp16 scale.
            20 => {
                const KVALUES: [f32; 16] =
                    [-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0];
                let d = h16(&b[0..2]);
                let qs = &b[2..18];
                for j in 0..16 {
                    chunk[j] = d * KVALUES[(qs[j] & 0xF) as usize];
                    chunk[j + 16] = d * KVALUES[(qs[j] >> 4) as usize];
                }
            }
            _ => unreachable!(),
        }
    }
    Ok(())
}

fn dequantize_q2_k(row: &[u8], out: &mut [f32]) -> Result<()> {
    if out.len() != 256 {
        bail!(Shape, "q2_k rows must have 256 values per superblock");
    }
    let scales = &row[..16];
    let qs = &row[16..80];
    let d = h16(&row[80..82]);
    let min = h16(&row[82..84]);
    let mut is = 0;
    let mut pos = 0;
    for q in qs.chunks_exact(32) {
        let mut shift = 0;
        for _ in 0..4 {
            let sc = scales[is];
            is += 1;
            let (dl, ml) = (d * (sc & 0xF) as f32, min * (sc >> 4) as f32);
            for l in 0..16 {
                out[pos] = dl * ((q[l] >> shift) & 3) as f32 - ml;
                pos += 1;
            }
            let sc = scales[is];
            is += 1;
            let (dl, ml) = (d * (sc & 0xF) as f32, min * (sc >> 4) as f32);
            for l in 0..16 {
                out[pos] = dl * ((q[l + 16] >> shift) & 3) as f32 - ml;
                pos += 1;
            }
            shift += 2;
        }
    }
    Ok(())
}

fn dequantize_q3_k(row: &[u8], out: &mut [f32]) -> Result<()> {
    if out.len() != 256 {
        bail!(Shape, "q3_k rows must have 256 values per superblock");
    }
    let hm = &row[..32];
    let qbase = &row[32..96];
    let packed = &row[96..108];
    let d_all = h16(&row[108..110]);
    let kmask1 = 0x0303_0303u32;
    let kmask2 = 0x0f0f_0f0fu32;
    let mut aux = [0u32; 4];
    for i in 0..3 {
        aux[i] = u32::from_le_bytes(packed[i * 4..i * 4 + 4].try_into().expect("4 bytes"));
    }
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | ((tmp & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    let scales: Vec<i8> = aux.iter().flat_map(|x| x.to_le_bytes()).map(|b| b as i8).collect();
    let mut is = 0;
    let mut m = 1u8;
    let mut pos = 0;
    for q in qbase.chunks_exact(32) {
        let mut shift = 0;
        for _ in 0..4 {
            for half in [0usize, 16] {
                let dl = d_all * (scales[is] as f32 - 32.0);
                is += 1;
                for l in 0..16 {
                    let high = if hm[l + half] & m != 0 { 0 } else { 4 };
                    out[pos] = dl * (((q[l + half] >> shift) & 3) as i32 - high) as f32;
                    pos += 1;
                }
            }
            shift += 2;
            m = m.wrapping_shl(1);
        }
    }
    Ok(())
}

fn dequantize_q45_k(ty: u32, row: &[u8], out: &mut [f32]) -> Result<()> {
    if out.len() != 256 {
        bail!(Shape, "q4_k/q5_k rows must have 256 values per superblock");
    }
    let d = h16(&row[0..2]);
    let min = h16(&row[2..4]);
    let scales = &row[4..16];
    let (qs, qh) = if ty == 12 { (&row[16..144], None) } else { (&row[48..176], Some(&row[16..48])) };
    let mut is = 0;
    let mut pos = 0;
    let (mut u1, mut u2) = (1u8, 2u8);
    for q in qs.chunks_exact(32) {
        let (sc, m) = get_scale_min_k4(is, scales);
        let (d1, m1) = (d * sc as f32, min * m as f32);
        let (sc, m) = get_scale_min_k4(is + 1, scales);
        let (d2, m2) = (d * sc as f32, min * m as f32);
        for l in 0..32 {
            let hi = qh.is_some_and(|h| h[l] & u1 != 0) as i32 * 16;
            out[pos] = d1 * ((q[l] & 0xF) as i32 + hi) as f32 - m1;
            pos += 1;
        }
        for l in 0..32 {
            let hi = qh.is_some_and(|h| h[l] & u2 != 0) as i32 * 16;
            out[pos] = d2 * ((q[l] >> 4) as i32 + hi) as f32 - m2;
            pos += 1;
        }
        is += 2;
        u1 = u1.wrapping_shl(2);
        u2 = u2.wrapping_shl(2);
    }
    Ok(())
}

fn dequantize_q6_k(row: &[u8], out: &mut [f32]) -> Result<()> {
    if out.len() != 256 {
        bail!(Shape, "q6_k rows must have 256 values per superblock");
    }
    let d = h16(&row[208..210]);
    let scales = &row[192..208];
    let mut pos = 0;
    for half in 0..2 {
        let ql = &row[half * 64..half * 64 + 64];
        let qh = &row[128 + half * 32..128 + half * 32 + 32];
        let sc = &scales[half * 8..half * 8 + 8];
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) as i8 as i32 - 32;
            let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 as i32 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 as i32 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 as i32 - 32;
            out[pos + l] = d * (sc[is] as i8) as f32 * q1 as f32;
            out[pos + l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
            out[pos + l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
            out[pos + l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
        }
        pos += 128;
    }
    Ok(())
}

fn dequantize_tq2(row: &[u8], out: &mut [f32]) -> Result<()> {
    if out.len() != 256 {
        bail!(Shape, "tq2_0 rows must have 256 values per block");
    }
    let d = h16(&row[64..66]);
    let mut pos = 0;
    for q in row[..64].chunks_exact(32) {
        for shift in [0, 2, 4, 6] {
            for &b in q {
                out[pos] = ((((b >> shift) & 3) as i32) - 1) as f32 * d;
                pos += 1;
            }
        }
    }
    Ok(())
}

fn dequantize_tq1(row: &[u8], out: &mut [f32]) -> Result<()> {
    if out.len() != 256 {
        bail!(Shape, "tq1_0 rows must have 256 values per block");
    }
    let d = h16(&row[52..54]);
    let pow3 = [1u8, 3, 9, 27, 81, 243];
    let qs = &row[..48];
    let mut pos = 0;
    for n in 0..5 {
        for &q0 in &qs[..32] {
            let q = q0.wrapping_mul(pow3[n]);
            let xi = ((q as u16 * 3) >> 8) as i32;
            out[pos] = (xi - 1) as f32 * d;
            pos += 1;
        }
    }
    for n in 0..5 {
        for &q0 in &qs[32..48] {
            let q = q0.wrapping_mul(pow3[n]);
            let xi = ((q as u16 * 3) >> 8) as i32;
            out[pos] = (xi - 1) as f32 * d;
            pos += 1;
        }
    }
    for n in 0..4 {
        for &q0 in &row[48..52] {
            let q = q0.wrapping_mul(pow3[n]);
            let xi = ((q as u16 * 3) >> 8) as i32;
            out[pos] = (xi - 1) as f32 * d;
            pos += 1;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_f16(out: &mut [u8], x: f32) {
        out[..2].copy_from_slice(&Half::F16.encode(x).to_le_bytes());
    }

    #[test]
    /// IQ4_NL: fp16 scale times the fixed nonlinear table, low nibble first
    /// half / high nibble second half, verified against the ggml reference
    /// layout (`y[j] = d·kvalues[qs[j]&0xf]`, `y[j+16] = d·kvalues[qs[j]>>4]`).
    #[test]
    fn dequantize_iq4nl_matches_reference_layout() {
        const KVALUES: [f32; 16] =
            [-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0];
        let mut row = vec![0u8; 18];
        // scale 0.5 in fp16
        row[0..2].copy_from_slice(&crate::dtype::Half::F16.encode(0.5).to_le_bytes());
        for j in 0..16 {
            row[2 + j] = (j as u8) | ((15 - j as u8) << 4);
        }
        let mut out = vec![0.0f32; 32];
        dequantize_row(20, &row, &mut out).expect("iq4nl dequantizes");
        for j in 0..16 {
            assert_eq!(out[j], 0.5 * KVALUES[j], "low nibble position {j}");
            assert_eq!(out[j + 16], 0.5 * KVALUES[15 - j], "high nibble position {j}");
        }
    }

    fn dequantize_q4_0_matches_reference_layout() {
        let mut row = vec![0u8; 18];
        put_f16(&mut row, 0.5);
        for j in 0..16 {
            row[2 + j] = 15;
        }
        let mut out = [0.0; 32];
        dequantize_row(2, &row, &mut out).unwrap();
        assert_eq!(&out[..16], &[3.5; 16]);
        assert_eq!(&out[16..], &[-4.0; 16]);
    }

    #[test]
    fn dequantize_q8_0_matches_reference_layout() {
        let mut row = vec![0u8; 34];
        put_f16(&mut row, 0.25);
        row[2..].copy_from_slice(&(0..32).map(|i| i as i8).map(|x| x as u8).collect::<Vec<_>>());
        let mut out = [0.0; 32];
        dequantize_row(8, &row, &mut out).unwrap();
        for (i, v) in out.iter().enumerate() {
            assert_eq!(*v, i as f32 * 0.25);
        }
    }

    #[test]
    fn dequantize_tq2_preserves_ternary_codes() {
        let mut row = vec![0u8; 66];
        put_f16(&mut row[64..], 1.0);
        // Every 2-bit lane is 10 (+1): the first output of each shift group is +1.
        row[..64].fill(0b1010_1010);
        let mut out = [0.0; 256];
        dequantize_row(35, &row, &mut out).unwrap();
        assert!(out.iter().all(|&x| x == 1.0));
    }
}

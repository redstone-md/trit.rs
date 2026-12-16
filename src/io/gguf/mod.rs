//! Memory-mapped GGUF import (llama.cpp's GGML Universal Format).
//!
//! The reader is deliberately a [`TensorSource`], not a separate model loader:
//! projections are dequantised row-by-row and packed straight into trit's 2-bit
//! layout, so conversion never materialises a whole fp32 model in memory.

mod config;
mod dequant;
mod meta;
mod tensor;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::{TensorEntry, TensorSource};
use crate::dtype::DType;
use crate::models::{KimiDeltaAttention, TransformerConfig};
use crate::quant::{HalfMatrix, PackedTernary, TernaryLayout};
use crate::storage::{ByteStorage, MappedFile};
use crate::tensor::Tensor;
use crate::tokenizer::AnyTokenizer;
use crate::{bail, Result};

pub use dequant::dequantize_row;
use meta::{Cursor, MetaValue};
use tensor::{type_name, type_spec, type_supported, TensorInfo};

pub const MAGIC: [u8; 4] = *b"GGUF";
const DEFAULT_ALIGNMENT: usize = 32;
const MAX_IMPORTED_CONTEXT: usize = 32768;
/// trit name ending of a delta-rule layer's decay-rate logarithms.
const A_LOG_SUFFIX: &str = ".A_log";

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
        let mut c = Cursor::new(&file);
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

    /// Check every tensor, whatever its rank (fused expert tensors are 3-D),
    /// against the file: a supported, block-aligned encoding, no empty
    /// dimension and data inside the mapping. Slicing relies on it.
    fn validate_tensors(&self) -> Result<()> {
        for (name, t) in &self.tensors {
            let fail = |msg: String| Err(self.file.error(format!("tensor '{name}' {msg}")));
            let Some((bs, _, ty)) = type_spec(t.ty) else {
                return fail(format!(
                    "uses unsupported type {} ({}); supported: f32/f16/bf16, q4_0/q4_1/q5_0/q5_1/q8_0/q2_k..q6_k, tq1_0/tq2_0",
                    t.ty,
                    type_name(t.ty)
                ));
            };
            if t.dims.contains(&0) {
                return fail(format!("has an empty dimension: {:?}", t.dims));
            }
            if t.dims[0] % bs != 0 {
                return fail(format!("({ty}) has {} columns, not a multiple of block size {bs}", t.dims[0]));
            }
            let end = t.byte_len().and_then(|n| n.checked_add(t.offset)).and_then(|x| x.checked_add(self.data_start));
            if end.is_none_or(|x| x > self.file.len()) {
                return fail("is out of bounds".into());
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
        let Some(pattern) = crate::tokenizer::Pattern::from_gguf_pre(pre) else {
            bail!(Config, "GGUF tokenizer pre-tokeniser '{pre}' is not supported; pass --tokenizer");
        };
        let eos = gmeta("tokenizer.ggml.eos_token_id").and_then(MetaValue::as_u64).map(|x| x as u32);
        let template = gmeta("tokenizer.chat_template").and_then(MetaValue::as_str).map(String::from);
        let tok = crate::tokenizer::HfBpeTokenizer::from_parts(tokens, &merges, added, pattern, eos)?;
        Ok(Some(AnyTokenizer::Hf(tok.with_chat_template(template))))
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Every tensor as stored (GGML type names, dimensions outermost first).
    pub fn tensor_entries(&self) -> Vec<TensorEntry> {
        let entry = |(name, t): (&String, &TensorInfo)| TensorEntry {
            name: name.clone(),
            dtype: type_name(t.ty).into(),
            shape: t.dims.iter().rev().copied().collect(),
            nbytes: t.nbytes().map(|n| n as u64),
        };
        self.tensors.iter().map(entry).collect()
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
            // Kimi Delta Attention (llama.cpp kimi-linear naming); `ssm_a`
            // holds -exp(A_log), inverted in `dense`.
            "self_attn.q_conv1d.weight" => "ssm_conv1d_q.weight",
            "self_attn.k_conv1d.weight" => "ssm_conv1d_k.weight",
            "self_attn.v_conv1d.weight" => "ssm_conv1d_v.weight",
            "self_attn.f_a_proj.weight" => "ssm_f_a.weight",
            "self_attn.f_b_proj.weight" => "ssm_f_b.weight",
            "self_attn.b_proj.weight" => "ssm_beta.weight",
            "self_attn.g_a_proj.weight" => "ssm_g_a.weight",
            "self_attn.g_b_proj.weight" => "ssm_g_b.weight",
            "self_attn.o_norm.weight" => "ssm_norm.weight",
            "self_attn.A_log" => "ssm_a",
            "self_attn.dt_bias" => "ssm_dt.bias",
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
        // The MoE correction bias is `exp_probs_b.bias` in llama.cpp
        // conversions, but some writers store it with the `.weight` suffix.
        // Only that vector may swap suffixes: for any other name a missing
        // `.bias` would otherwise resolve to the projection matrix itself.
        let gg = if !self.tensors.contains_key(&gg) && gg.contains(".exp_probs_b.") {
            if gg.ends_with(".bias") {
                gg.replace(".bias", ".weight")
            } else {
                gg.replace(".weight", ".bias")
            }
        } else {
            gg
        };
        let t = self.tensors.get(&gg)?;
        match expert {
            Some(e) if t.dims.len() == 3 => Some((std::borrow::Cow::Owned(t.expert_view(e).ok()?), None)),
            Some(_) | None => Some((std::borrow::Cow::Borrowed(t), None)),
        }
    }

    fn range(&self, t: &TensorInfo) -> std::ops::Range<usize> {
        let start = self.data_start + t.offset;
        start..start + t.byte_len().expect("validated")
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

    /// `kv_b_proj` of an MLA layer stored split for llama.cpp's absorbed
    /// attention: `attn_k_b` holds each head's key rows transposed
    /// (`[heads, kv_lora, nope]`), `attn_v_b` its value rows
    /// (`[heads, v, kv_lora]`). Joined back into `[heads · (nope + v), kv_lora]`.
    fn joined_kv_b(&self, name: &str) -> Option<Result<Tensor>> {
        let layer = name.strip_prefix("layers.")?.strip_suffix(".self_attn.kv_b_proj.weight")?;
        let k_b = self.tensors.get(&format!("blk.{layer}.attn_k_b.weight"))?;
        let v_b = self.tensors.get(&format!("blk.{layer}.attn_v_b.weight"))?;
        Some((|| {
            let (&[nope, lora, heads], &[lora_v, width, heads_v]) = (&k_b.dims[..], &v_b.dims[..]) else {
                bail!(Format, "layer {layer}: attn_k_b {:?} and attn_v_b {:?} are not 3-D", k_b.dims, v_b.dims);
            };
            if (lora_v, heads_v) != (lora, heads) {
                bail!(Format, "layer {layer}: attn_k_b {:?} and attn_v_b {:?} disagree", k_b.dims, v_b.dims);
            }
            let (keys, values) = (self.dequantize_tensor(&k_b.rows_view())?, self.dequantize_tensor(&v_b.rows_view())?);
            let rows = nope + width;
            let mut out = vec![0.0; heads * rows * lora];
            for (h, head) in out.chunks_exact_mut(rows * lora).enumerate() {
                let (k_rows, v_rows) = head.split_at_mut(nope * lora);
                for (j, key) in keys[h * lora * nope..(h + 1) * lora * nope].chunks_exact(nope).enumerate() {
                    key.iter().enumerate().for_each(|(n, &x)| k_rows[n * lora + j] = x);
                }
                v_rows.copy_from_slice(&values[h * width * lora..(h + 1) * width * lora]);
            }
            Tensor::try_from_vec(out, vec![heads * rows, lora])
        })())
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
        let Some((t, _)) = self.locate(name) else { return self.joined_kv_b(name) };
        Some((|| {
            let (rows, cols) = t.matrix_shape()?;
            let mut values = self.dequantize_tensor(&t)?;
            // llama.cpp stores the decay rates of delta-rule layers as -exp(A_log).
            if name.ends_with(A_LOG_SUFFIX) {
                values.iter_mut().for_each(|a| *a = (-*a).ln());
            }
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
        // KDA's low-rank gates and β stay dense, as Gated DeltaNet's (`linear_attn.*`).
        let gate = KimiDeltaAttention::DENSE_PROJECTIONS.iter().any(|p| name.ends_with(&format!(".{p}.weight")));
        let projection = !gate
            && (name.contains(".self_attn.") && name.ends_with("_proj.weight") || name.contains(".mlp.") && name.ends_with("_proj.weight"));
        // Token tables pack only when every group is ternary (a ternary-trained
        // model's table stored as q6_K/q8_0): the 2-bit head then reads an
        // eighth of the bytes of an f16 one per decoded token. Others stay dense.
        let table = matches!(name, "embed_tokens.weight" | "lm_head.weight");
        if !projection && !table {
            return None;
        }
        let (t, _) = self.locate(name)?;
        let (rows, cols) = t.matrix_shape().ok()?;
        if rows <= 1 {
            return None;
        }
        let row = |r: usize, out: &mut [f32]| self.dequantize_row(&t, r, out);
        if projection {
            return Some(PackedTernary::from_group_rows(rows, cols, TernaryLayout::COMPUTE, row));
        }
        PackedTernary::from_ternary_group_rows(rows, cols, TernaryLayout::COMPUTE, row).transpose()
    }
}

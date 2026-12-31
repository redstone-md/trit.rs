//! Memory-mapped GGUF import (llama.cpp's GGML Universal Format).
//!
//! The reader is deliberately a [`TensorSource`], not a separate model loader:
//! projections are dequantised row-by-row and packed straight into trit's 2-bit
//! layout, so conversion never materialises a whole fp32 model in memory.

mod config;
mod dequant;
mod hadamard;
mod meta;
mod names;
mod rows;
mod shards;
mod tensor;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::{TensorEntry, TensorSource, Unread};
use crate::dtype::DType;
use crate::kernels;
use crate::models::{GatedDeltaNet, KimiDeltaAttention, Mla, TransformerConfig};
use crate::nn::{ProjectionKind, RowTable};
use crate::quant::{CodebookMatrix, HalfMatrix, PackedTernary, Q8Matrix, TernaryLayout, CODEBOOK_BLOCK};
use crate::storage::ByteStorage;
use crate::tensor::Tensor;
use crate::tokenizer::AnyTokenizer;
use crate::{bail, Result, TritError};

pub use dequant::dequantize_row;
use hadamard::Hadamard;
use meta::MetaValue;
use names::{BITNET_B158, QWEN35, QWEN4};
use shards::{Shard, Shards};
use tensor::{codebook_of, supported_types, type_name, type_spec, TensorInfo, I2_S};

pub const MAGIC: [u8; 4] = *b"GGUF";
/// In the names of the weights of experts, but not of shared ones.
const EXPERT_LIST: &str = ".experts.";
/// Pre-tokeniser of GLM models: words that are tokens are not merged.
const GLM_PRE: &str = "glm4";
const MAX_IMPORTED_CONTEXT: usize = 32768;
/// trit name ending of a delta-rule layer's decay-rate logarithms.
const A_LOG_SUFFIX: &str = ".A_log";

/// A memory-mapped GGUF model (in one or several files) exposing LLaMA-family weights as a tensor source.
pub struct GgufModel {
    files: Vec<Shard>,
    path: PathBuf,
    metadata: BTreeMap<String, MetaValue>,
    tensors: BTreeMap<String, TensorInfo>,
    config: TransformerConfig,
    arch: String,
    /// See [`LoadOptions::light_attention`](super::LoadOptions::light_attention).
    light_attention: bool,
    /// Input rotations folded into the weights (PrismML).
    hadamard: Option<Hadamard>,
}

impl GgufModel {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let Shards { files, metadata, tensors } = Shards::open(&path)?;
        let config = TransformerConfig::DEFAULTS;
        let mut model = Self { files, path, metadata, tensors, config, arch: String::new(), light_attention: false, hadamard: None };
        model.validate_tensors()?;
        model.arch = model.metadata.get("general.architecture").and_then(MetaValue::as_str).unwrap_or_default().to_ascii_lowercase();
        model.hadamard = Hadamard::read(&model)?;
        model.config = model.read_config()?;
        Ok(model)
    }

    pub fn light_attention(self, light_attention: bool) -> Self {
        Self { light_attention, ..self }
    }

    /// Check every tensor, whatever its rank (fused expert tensors are 3-D),
    /// against the file: a supported, block-aligned encoding, no empty
    /// dimension and data inside the mapping. Slicing relies on it.
    fn validate_tensors(&self) -> Result<()> {
        for (name, t) in &self.tensors {
            let Shard { file, data_start } = &self.files[t.shard];
            let fail = |msg: String| Err(file.error(format!("tensor '{name}' {msg}")));
            let Some((bs, _, ty)) = type_spec(t.ty) else {
                return fail(format!("uses unsupported type {}; supported: {}", t.ty, supported_types()));
            };
            if t.dims.contains(&0) {
                return fail(format!("has an empty dimension: {:?}", t.dims));
            }
            if t.dims[0] % bs != 0 {
                return fail(format!("({ty}) has {} columns, not a multiple of block size {bs}", t.dims[0]));
            }
            if t.ty == I2_S && t.dims.len() > 2 {
                return fail(format!("({ty}) must be a matrix, not {:?}", t.dims));
            }
            let end = t.byte_len().and_then(|n| n.checked_add(t.offset)).and_then(|x| x.checked_add(*data_start));
            if end.is_none_or(|x| x > file.len()) {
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
        // The published BitNet b1.58 2B4T file does not name its pre-tokenizer: Llama 3's.
        let unnamed = if self.arch == BITNET_B158 { "llama-bpe" } else { "gpt2" };
        let pre = gmeta("tokenizer.ggml.pre").and_then(MetaValue::as_str).unwrap_or(unnamed);
        let Some(pattern) = crate::tokenizer::Pattern::from_gguf_pre(pre) else {
            bail!(Config, "GGUF tokenizer pre-tokeniser '{pre}' is not supported; pass --tokenizer");
        };
        let eos = gmeta("tokenizer.ggml.eos_token_id").and_then(MetaValue::as_u64).map(|x| x as u32);
        let template = gmeta("tokenizer.chat_template").and_then(MetaValue::as_str).map(String::from);
        let tok = crate::tokenizer::HfBpeTokenizer::from_parts(tokens, &merges, added, pattern, pre == GLM_PRE, eos)?;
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
            nbytes: t.byte_len().map(|n| n as u64),
        };
        self.tensors.iter().map(entry).collect()
    }

    /// Names of the raw GGUF tensors, for diagnostics.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// GGUF name of the trit parameter `name` and, in fused expert tensors,
    /// its expert (see [`names::tensor_name`]); the file may not have it.
    fn stored_name(&self, name: &str) -> Option<(String, Option<usize>)> {
        let (gg, expert) = match name.strip_prefix("mtp.") {
            Some(part) => names::prediction_tensor_name(&self.arch, part, self.config.num_layers)?,
            None => names::tensor_name(&self.arch, name)?,
        };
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
        Some((gg, expert))
    }

    fn locate(&self, name: &str) -> Option<(std::borrow::Cow<'_, TensorInfo>, Option<usize>)> {
        let (gg, expert) = self.stored_name(name)?;
        let Some(t) = self.tensors.get(&gg) else {
            return Some((std::borrow::Cow::Owned(self.merged_part(&gg)?), None));
        };
        match expert {
            Some(e) if t.dims.len() == 3 => Some((std::borrow::Cow::Owned(t.expert_view(e).ok()?), None)),
            Some(_) | None => Some((std::borrow::Cow::Borrowed(t), None)),
        }
    }

    /// The rows of the tensor `gg` within the one it is merged into, if any.
    fn merged_part(&self, gg: &str) -> Option<TensorInfo> {
        let l = self.config.linear_attention.filter(|_| [QWEN35, QWEN4].contains(&self.arch.as_str()))?;
        let (name, second) = names::merged_name(gg)?;
        let first_rows = if name.contains(".ssm_") { l.value_heads } else { 2 * l.key_size() + l.value_size() };
        self.tensors.get(&name)?.split_view(first_rows, second).ok()
    }

    /// The attention projection `name` in 3 bits, if it is to be and `t` holds
    /// it in more than 4.
    fn light(&self, name: &str, t: &TensorInfo) -> Option<Result<CodebookMatrix>> {
        let attention = name.contains(".self_attn.") && name.ends_with("_proj.weight");
        let (values, bytes, _) = type_spec(t.ty)?;
        let quantised = values > 1 && 8 * bytes > 4 * values;
        let (rows, cols) = t.matrix_shape().ok()?;
        if !(self.light_attention && attention && quantised && rows > 1 && cols.is_multiple_of(CODEBOOK_BLOCK)) {
            return None;
        }
        Some(self.rows(name, t).map(|stored| {
            let (rows, cols) = stored.shape();
            CodebookMatrix::quantize_q3(rows, cols, |r, out| stored.read(r, out))
        }))
    }

    /// The `f32` matrix `t` of a model that is not ternary in half its memory,
    /// if all of its values are bf16 ones, as converters write them.
    fn narrowed(&self, name: &str, t: &TensorInfo) -> Option<Result<HalfMatrix>> {
        let (rows, cols) = t.matrix_shape().ok()?;
        if self.config.projection != ProjectionKind::Dense || rows <= 1 || self.orders(name, t) != (None, None) {
            return None;
        }
        let bytes = self.storage(t);
        let (values, _) = bytes.as_chunks::<4>();
        let halves: Option<Vec<[u8; 2]>> = values.iter().map(|&[a, b, c, d]| (a == 0 && b == 0).then_some([c, d])).collect();
        Some(HalfMatrix::from_storage(ByteStorage::owned(halves?.into_flattened()), rows, cols, DType::BF16))
    }

    fn storage(&self, t: &TensorInfo) -> ByteStorage {
        let Shard { file, data_start } = &self.files[t.shard];
        let start = data_start + t.offset;
        file.storage(start..start + t.byte_len().expect("validated"))
    }

    /// A format error about the model, naming its (first) file.
    fn error(&self, msg: impl std::fmt::Display) -> TritError {
        self.files[0].file.error(msg)
    }

    /// `kv_b_proj` of an MLA layer stored split for llama.cpp's absorbed
    /// attention: `attn_k_b` holds each head's key rows transposed
    /// (`[heads, kv_lora, nope]`), `attn_v_b` its value rows
    /// (`[heads, v, kv_lora]`). Joined back into `[heads · (nope + v), kv_lora]`.
    fn joined_kv_b(&self, name: &str) -> Option<Result<Tensor>> {
        let [k_b, v_b] = names::split_kv_b(name)?;
        let (k_b, v_b) = (self.tensors.get(&k_b)?, self.tensors.get(&v_b)?);
        Some((|| {
            let (&[nope, lora, heads], &[lora_v, width, heads_v]) = (&k_b.dims[..], &v_b.dims[..]) else {
                bail!(Format, "'{name}': attn_k_b {:?} and attn_v_b {:?} are not 3-D", k_b.dims, v_b.dims);
            };
            if (lora_v, heads_v) != (lora, heads) {
                bail!(Format, "'{name}': attn_k_b {:?} and attn_v_b {:?} disagree", k_b.dims, v_b.dims);
            }
            let (keys, values) = (self.rows(name, &k_b.rows_view())?.to_vec(), self.rows(name, &v_b.rows_view())?.to_vec());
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
}

impl TensorSource for GgufModel {
    fn describe(&self) -> String {
        format!("GGUF model at {}", self.path.display())
    }

    fn dense(&self, name: &str) -> Option<Result<Tensor>> {
        if let Some(module) = name.strip_suffix(".signs") {
            return self.signs(module).map(Ok);
        }
        let Some((t, _)) = self.locate(name) else { return self.joined_kv_b(name) };
        Some((|| {
            let stored = self.rows(name, &t)?;
            let ((rows, cols), mut values) = (stored.shape(), stored.to_vec());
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
            0 => return self.narrowed(name, &t),
            1 => DType::F16,
            30 => DType::BF16,
            _ => return None,
        };
        // The storage is used in place: its values cannot be reordered.
        if self.orders(name, &t) != (None, None) {
            return None;
        }
        let (rows, cols) = t.matrix_shape().ok()?;
        (rows > 1).then(|| HalfMatrix::from_storage(self.storage(&t), rows, cols, dtype))
    }

    fn packed(&self, name: &str) -> Option<Result<PackedTernary>> {
        // KDA's low-rank gates and β stay dense, as Gated DeltaNet's `in_proj_a`
        // and `in_proj_b`, and so does what latent attention takes apart.
        let mut unpacked = KimiDeltaAttention::DENSE_PROJECTIONS.iter().chain(&Mla::DENSE_PROJECTIONS);
        let projection = !unpacked.any(|p| name.ends_with(&format!(".{p}.weight")))
            && (name.contains(".self_attn.") && name.ends_with("_proj.weight")
                || name.contains(".mlp.") && name.ends_with("_proj.weight")
                || name
                    .split_once(".linear_attn.")
                    .is_some_and(|(_, leaf)| leaf.strip_suffix(".weight").is_some_and(|p| GatedDeltaNet::BLOCK_PROJECTIONS.contains(&p))));
        // Token tables pack only when every group is ternary (a ternary-trained
        // model's table stored as q6_K/q8_0): the 2-bit head then reads an
        // eighth of the bytes of an f16 one per decoded token. Others stay dense.
        let table = matches!(name, "embed_tokens.weight" | "lm_head.weight");
        let dense = projection && self.config.projection == ProjectionKind::Dense;
        if !projection && !table || dense {
            return None;
        }
        let (t, _) = self.locate(name)?;
        let stored = match self.rows(name, &t) {
            Ok(stored) => stored,
            Err(e) => return Some(Err(e)),
        };
        let (rows, cols) = stored.shape();
        if rows <= 1 {
            return None;
        }
        let row = |r: usize, out: &mut [f32]| stored.read(r, out);
        if projection {
            return Some(PackedTernary::from_group_rows(rows, cols, TernaryLayout::COMPUTE, row));
        }
        PackedTernary::from_ternary_group_rows(rows, cols, TernaryLayout::COMPUTE, row).transpose()
    }

    /// The quantised matrices of a model that is not ternary: 8-bit values
    /// take a quarter of the memory of the `f32` ones they stand for.
    fn q8(&self, name: &str) -> Option<Result<Q8Matrix>> {
        if self.config.projection != ProjectionKind::Dense {
            return None;
        }
        let quantised = |t: &TensorInfo| type_spec(t.ty).is_some_and(|(values, ..)| values > 1);
        let Some((t, _)) = self.locate(name) else {
            let [k_b, _] = names::split_kv_b(name)?;
            self.tensors.get(&k_b).filter(|t| quantised(t))?;
            return self.joined_kv_b(name).map(|t| t.and_then(|t| Q8Matrix::quantize(&t.data(), t.size(0), t.size(1))));
        };
        if !quantised(&t) || t.matrix_shape().ok()?.0 <= 1 {
            return None;
        }
        Some(self.rows(name, &t).map(|stored| {
            let (rows, cols) = stored.shape();
            Q8Matrix::quantize_rows(rows, cols, |r, out| stored.read(r, out))
        }))
    }

    fn codebook(&self, name: &str) -> Option<Result<CodebookMatrix>> {
        let (t, _) = self.locate(name)?;
        if let Some(light) = self.light(name, &t) {
            return Some(light);
        }
        let codebook = codebook_of(t.ty)?;
        let stored = match self.rows(name, &t) {
            Ok(stored) => stored,
            Err(e) => return Some(Err(e)),
        };
        // Experts of a model that does not fit in memory are read when chosen.
        let outgrows_memory = self.storage(&t).outgrows_memory();
        let streamed = outgrows_memory && name.contains(EXPERT_LIST);
        // K-quants take less memory than 8-bit copies, which are as fast or
        // faster where there is room for them.
        let native = !codebook.is_linear()
            || self.config.projection == ProjectionKind::Dense
                && outgrows_memory
                && stored.shape().0 > 1
                && !stored.columns_moved()
                && (streamed || kernels::codebook::vectorised());
        if !native {
            return None;
        }
        let matrix = stored.codebook()?;
        Some(if streamed { matrix } else { matrix.map(CodebookMatrix::into_memory) })
    }

    fn table(&self, name: &str) -> Option<Result<Arc<dyn RowTable>>> {
        let (t, _) = self.locate(name)?;
        Some(self.rows(name, &t).map(|rows| Arc::new(rows) as Arc<dyn RowTable>))
    }

    fn unread(&self, requested: &BTreeSet<String>) -> Vec<Unread> {
        let mut read = BTreeSet::new();
        for name in requested {
            let Some((gg, _)) = self.stored_name(name) else { continue };
            read.extend(names::merged_name(&gg).map(|(merged, _)| merged));
            read.extend(names::split_kv_b(name).into_iter().flatten());
            read.insert(gg);
        }
        let blocks = self.config.num_layers..self.opt_u64("block_count").unwrap_or(0);
        let prediction = |name: &str| name.contains(".nextn.") || names::block(name).is_some_and(|b| blocks.contains(&b));
        let unread = self.tensors.keys().filter(|n| !read.contains(*n) && !prediction(n));
        unread.map(|n| Unread { name: n.clone(), in_decoder: true }).collect()
    }
}

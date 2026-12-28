//! Import of HuggingFace Llama-family checkpoints (Llama, Mistral, BitNet
//! b1.58 reproductions, ...): `config.json` plus one or more safetensors shards.

mod bitnet;
mod config;
#[cfg(test)]
mod tests;
mod unread;

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use serde_json::Value;

use super::mlx::{MlxMatrix, MlxQuant};
use super::safetensors::SafeTensors;
use super::{TensorEntry, TensorSource, Unread};
use crate::models::names::{ATTN_SUB_NORM, EMBED_TOKENS, FFN_SUB_NORM, LM_HEAD, NORM};
use crate::models::TransformerConfig;
use crate::nn::join_path;
use crate::nn::names::WEIGHT;
use crate::quant::{HalfMatrix, PackedTernary, TernaryLayout};
use crate::storage::{read_json, read_text};
use crate::tensor::Tensor;
use crate::tokenizer::{AnyTokenizer, HfBpeTokenizer};
use crate::{bail, Result, TritError};

use bitnet::BitnetScale;
pub use config::config_from_hf;
use config::{preprocessing_from_hf, vision_from_hf};

/// File holding the model hyper-parameters.
pub const CONFIG_FILE: &str = "config.json";
pub const GENERATION_CONFIG_FILE: &str = "generation_config.json";
pub const TOKENIZER_FILE: &str = "tokenizer.json";
/// Image preprocessing settings of vision-language models.
pub const PREPROCESSOR_CONFIG_FILE: &str = "preprocessor_config.json";
/// Prefix of decoder tensors in HuggingFace checkpoints.
const MODEL_PREFIX: &str = "model.";

/// Longest context for which rotary tables are precomputed on import.
const MAX_IMPORTED_CONTEXT: usize = 32768;

/// A HuggingFace model directory.
pub struct HfModel {
    dir: PathBuf,
    shards: Vec<SafeTensors>,
    index: HashMap<String, usize>,
    config: TransformerConfig,
    /// Prefix of decoder tensors (`model.`, or `model.language_model.` and
    /// `language_model.model.` in multimodal checkpoints).
    model_prefix: String,
    /// Prefix of the output head (`` or `language_model.`).
    head_prefix: String,
    /// The checkpoint stores RMSNorm weights as offsets from one (`x · (1 + w)`,
    /// Qwen3.5 / Qwen3-Next); they are converted on load.
    norm_offset: bool,
    /// Decoder layers stored after those of the model for multi-token
    /// prediction (`num_nextn_predict_layers`), which trit does not read.
    prediction_layers: usize,
    /// MLX affine quantisation of the checkpoint (`quantization` in its config).
    mlx: Option<MlxQuant>,
    /// Encoding of the ternary weights of a BitNet checkpoint stored packed.
    bitnet: Option<BitnetScale>,
    /// Per-module MLX settings overriding `mlx`, by checkpoint name without `.weight`.
    mlx_overrides: HashMap<String, MlxQuant>,
}

/// Prefixes of the vision tower in checkpoints: `transformers` (Qwen3.5, Qwen3-VL), older exports and mlx-vlm packs.
const VISION_PREFIXES: [&str; 3] = ["model.visual.", "visual.", "vision_tower."];
/// trit name of the vision tower's patch embedding (a `Conv3d` kernel in checkpoints).
const PATCH_EMBED: &str = "visual.patch_embed.proj.weight";

/// Decoder prefixes tried in order, with the matching output-head prefix.
const PREFIXES: [(&str, &str); 3] = [("model.", ""), ("model.language_model.", ""), ("language_model.model.", "language_model.")];

/// Norms stored as offsets from one in zero-centred checkpoints (the gated
/// norm inside linear attention is a plain RMSNorm).
fn is_zero_centred_norm(name: &str) -> bool {
    name == join_path(NORM, WEIGHT)
        || ["input_layernorm.weight", "post_attention_layernorm.weight", "q_norm.weight", "k_norm.weight"].iter().any(|s| name.ends_with(s))
}

impl HfModel {
    /// The weight files of the model directory `dir`, in order.
    pub fn shard_paths(dir: &Path) -> Result<Vec<PathBuf>> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
            .map_err(|e| TritError::io_at(dir, e))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
            .collect();
        paths.sort();
        Ok(paths)
    }

    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let config_path = dir.join(CONFIG_FILE);
        let raw: Value = read_json(&config_path)?;
        let paths = Self::shard_paths(&dir)?;
        if paths.is_empty() {
            return Err(TritError::format_at(&dir, "no .safetensors files"));
        }
        let shards = paths.iter().map(SafeTensors::open).collect::<Result<Vec<_>>>()?;
        let index = shards
            .iter()
            .enumerate()
            .flat_map(|(i, s)| s.names().chain(s.raw_names()).map(move |n| (n.to_string(), i)))
            .collect::<HashMap<_, _>>();
        let has = |n: &str| index.contains_key(n) || index.keys().any(|k| k.starts_with(n) && k[n.len()..].starts_with('.'));
        let (model_prefix, head_prefix) = PREFIXES
            .iter()
            .find(|(m, _)| has(&format!("{m}{EMBED_TOKENS}")) || has(&format!("{m}word_embeddings")))
            .copied()
            .unwrap_or(PREFIXES[0]);
        let has_lm_head = has(&format!("{head_prefix}{LM_HEAD}"));
        // Multimodal checkpoints nest the language model's settings.
        let text = if raw["text_config"].is_object() { &raw["text_config"] } else { &raw };
        // The errors of the settings in config.json name it, once.
        let in_config = |e: TritError| e.at(&config_path);
        let mut config = config_from_hf(text, has_lm_head).map_err(in_config)?;
        // Vision-language checkpoints: the tower is imported when its weights are there.
        if let Some(prefix) = VISION_PREFIXES.iter().find(|p| has(&format!("{p}patch_embed"))) {
            config.vision = vision_from_hf(&raw).map_err(in_config)?;
            match &mut config.vision {
                Some(vision) => vision.preprocessing = preprocessing_from_hf(&dir)?,
                None => eprintln!("warning: ignoring the vision tower ({prefix}*): config.json has no vision_config"),
            }
            config.validate().map_err(in_config)?;
        }
        // Folded PrismML packs rotate the inputs of listed weights (signs stored
        // next to them); the block size comes from the pack's Hadamard manifest.
        if let Some(file) = raw["hadamard_config"].as_str() {
            let path = dir.join(file);
            let manifest: Value = read_json(&path)?;
            if manifest["prism.hadamard.transform"].as_str() != Some("normalized-sylvester-walsh-hadamard")
                || manifest["prism.hadamard.axis"].as_str() != Some("input-last-dimension")
            {
                return Err(TritError::config("unsupported Hadamard manifest").at(&path));
            }
            config.hadamard_block = manifest["prism.hadamard.block_size"].as_u64().map(|b| b as usize);
        }
        let model_type = text["model_type"].as_str().unwrap_or_default();
        let q = &raw["quantization"];
        let mlx = MlxQuant::parse(q).map_err(in_config)?;
        let mlx_overrides = match q.as_object() {
            Some(entries) if mlx.is_some() => entries
                .iter()
                .filter(|(_, v)| v.is_object())
                .map(|(name, v)| Ok((name.clone(), MlxQuant::parse(v)?.unwrap_or(mlx.expect("checked above")))))
                .collect::<Result<_>>()
                .map_err(in_config)?,
            _ => HashMap::new(),
        };
        let norm_offset = (model_type.starts_with("qwen3_5") || model_type.starts_with("qwen3_next")) && !Self::mlx_layout(&shards, mlx);
        Ok(Self {
            dir,
            shards,
            index,
            config,
            model_prefix: model_prefix.into(),
            head_prefix: head_prefix.into(),
            norm_offset,
            prediction_layers: text["num_nextn_predict_layers"].as_u64().unwrap_or(0) as usize,
            mlx,
            bitnet: BitnetScale::parse(&text["quantization_config"]).map_err(in_config)?,
            mlx_overrides,
        })
    }

    /// Whether the weights went through mlx-lm's conversion, which already
    /// stores zero-centred norms as `1 + w`: quantised, or with depthwise
    /// convolutions in MLX's `[channels, kernel, 1]` layout (HF: `[channels, 1, kernel]`).
    fn mlx_layout(shards: &[SafeTensors], mlx: Option<MlxQuant>) -> bool {
        mlx.is_some()
            || shards.iter().any(|s| {
                s.names()
                    .find(|n| n.ends_with("conv1d.weight"))
                    .and_then(|n| s.shape(n))
                    .is_some_and(|shape| shape.len() == 3 && shape[2] == 1 && shape[1] > 1)
            })
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }

    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    /// Shard and HuggingFace name holding the trit parameter `name`.
    fn locate(&self, name: &str) -> Option<(&SafeTensors, String)> {
        let find = |hf: String| self.index.get(&hf).map(|&shard| (&self.shards[shard], hf));
        if let Some(rest) = name.strip_prefix("visual.") {
            return VISION_PREFIXES.iter().find_map(|p| find(format!("{p}{rest}")));
        }
        // Maple calls the token embedding `word_embeddings`; 1bitLLM's BitNet
        // code has names of its own for the sub-norms.
        let spellings = [("", ""), (EMBED_TOKENS, "word_embeddings"), (ATTN_SUB_NORM, "inner_attn_ln"), (FFN_SUB_NORM, "ffn_layernorm")];
        let aliases = spellings.iter().map(|(ours, theirs)| self.full_name(&name.replacen(ours, theirs, 1)));
        aliases.chain(kimi_expert_name(name).map(|n| self.full_name(&n))).find_map(find)
    }

    /// The patch embedding's `Conv3d` kernel as an `[out, channels · temporal · patch · patch]`
    /// matrix: PyTorch stores `[out, c, t, h, w]`, mlx-vlm `[out, t, h, w, c]`.
    fn patch_embedding(&self, t: Tensor) -> Result<Tensor> {
        let d = t.dims().to_vec();
        match d[..] {
            [_, _] => Ok(t),
            [o, 3, kt, kh, kw] => Ok(t.reshape([o, 3 * kt * kh * kw])),
            [o, kt, kh, kw, 3] => Ok(t.permute(&[0, 4, 1, 2, 3]).reshape([o, 3 * kt * kh * kw])),
            _ => bail!(Shape, "'{PATCH_EMBED}': unexpected Conv3d kernel shape {d:?}"),
        }
    }

    /// The MLX-quantised matrix stored for `name` (`<base>.weight` with
    /// `<base>.scales` and `<base>.biases`), if any.
    fn mlx_matrix(&self, name: &str) -> Option<Result<MlxMatrix>> {
        let (shard, hf) = self.locate(name)?;
        let raw = shard.raw(&hf)?;
        let base = hf.strip_suffix(".weight")?;
        let q = self.mlx_overrides.get(base).copied().or(self.mlx)?;
        Some(MlxMatrix::new(base, raw, q, |side| self.locate_raw(side)))
    }

    /// A float tensor by its full checkpoint name.
    fn locate_raw(&self, hf: &str) -> Option<Result<Tensor>> {
        self.index.get(hf).map(|&shard| self.shards[shard].tensor(hf))
    }

    /// Checkpoint name of a trit parameter for this directory's prefixes.
    fn full_name(&self, name: &str) -> String {
        if name.starts_with(LM_HEAD) {
            format!("{}{name}", self.head_prefix)
        } else {
            format!("{}{name}", self.model_prefix)
        }
    }

    /// HuggingFace tensor name of a trit parameter: decoder tensors live
    /// under `model.`, the output head at the top level.
    pub fn hf_name(name: &str) -> String {
        if name.starts_with(LM_HEAD) {
            name.to_string()
        } else {
            format!("{MODEL_PREFIX}{name}")
        }
    }
}

/// Kimi Linear's name of an expert-layer parameter: the layer is
/// `block_sparse_moe` and its routed experts are Mixtral-style `w1` (gate),
/// `w2` (down) and `w3` (up); the router and the shared experts keep their names.
fn kimi_expert_name(name: &str) -> Option<String> {
    let (layer, rest) = name.split_once(".mlp.")?;
    let rest = match rest.strip_prefix("experts.") {
        Some(post) => {
            let (expert, part) = post.split_once('.')?;
            let part = [("gate_proj.", "w1."), ("down_proj.", "w2."), ("up_proj.", "w3.")]
                .iter()
                .find_map(|(from, to)| part.strip_prefix(from).map(|tail| format!("{to}{tail}")))?;
            format!("experts.{expert}.{part}")
        }
        None => rest.to_string(),
    };
    Some(format!("{layer}.block_sparse_moe.{rest}"))
}

impl TensorSource for HfModel {
    fn describe(&self) -> String {
        format!("HuggingFace model at {}", self.dir.display())
    }

    fn dense(&self, name: &str) -> Option<Result<Tensor>> {
        if let Some(m) = self.mlx_matrix(name) {
            return Some(m.and_then(|m| m.to_tensor()));
        }
        let (shard, hf) = self.locate(name)?;
        let t = shard.tensor(&hf);
        if name == PATCH_EMBED {
            return Some(t.and_then(|t| self.patch_embedding(t)));
        }
        Some(if self.norm_offset && is_zero_centred_norm(name) { t.map(|t| t.add_scalar(1.0)) } else { t })
    }

    fn half(&self, name: &str) -> Option<Result<HalfMatrix>> {
        let (shard, hf) = self.locate(name)?;
        shard.half(&hf)
    }

    /// The packed weights of BitNet checkpoints, and MLX-quantised matrices
    /// that are ternary in 128-column groups (codes 0..=2 with `bias = -scale`,
    /// as PrismML's ternary Bonsai): both pack losslessly.
    fn packed(&self, name: &str) -> Option<Result<PackedTernary>> {
        if let Some(packed) = self.packed_bitnet(name) {
            return Some(packed);
        }
        let m = match self.mlx_matrix(name)? {
            Ok(m) => m,
            Err(e) => return Some(Err(e)),
        };
        match PackedTernary::from_ternary_group_rows(m.rows(), m.cols(), TernaryLayout::COMPUTE, |r, out| m.row(r, out)) {
            Ok(Some(p)) => Some(Ok(p)),
            // Not ternary: the caller falls back to the dequantised tensor.
            Ok(None) => None,
            Err(e) => Some(Err(e)),
        }
    }

    fn unread(&self, requested: &BTreeSet<String>) -> Vec<Unread> {
        self.unread_tensors(requested)
    }
}

impl HfModel {
    /// Every tensor of the shards as stored.
    pub fn tensor_entries(&self) -> Vec<TensorEntry> {
        self.shards.iter().flat_map(SafeTensors::tensor_entries).collect()
    }

    /// The directory's `tokenizer.json`, if any, ending text at the model's
    /// end-of-sequence token (`generation_config.json`, else `config.json`;
    /// the first of a list), with the chat template (see [`chat_template`]).
    pub fn tokenizer(&self) -> Result<Option<AnyTokenizer>> {
        let path = self.dir.join(TOKENIZER_FILE);
        if !path.exists() {
            return Ok(None);
        }
        let tok =
            HfBpeTokenizer::from_tokenizer_json(&read_text(&path)?).map_err(|e| e.at(&path))?.with_chat_template(chat_template(&self.dir));
        let read = |file: &str| -> Option<Value> { serde_json::from_str(&std::fs::read_to_string(self.dir.join(file)).ok()?).ok() };
        let eos = [GENERATION_CONFIG_FILE, CONFIG_FILE].iter().filter_map(|f| read(f)).find_map(|v| {
            let e = &v["eos_token_id"];
            e.as_u64().or_else(|| e.as_array()?.first()?.as_u64()).map(|id| id as u32)
        });
        Ok(Some(
            match eos {
                Some(id) => tok.with_eos(Some(id)),
                None => tok,
            }
            .into(),
        ))
    }
}

/// The chat template of a model directory: `chat_template.jinja`, else the
/// `chat_template` of `tokenizer_config.json` (the `default` one of a list).
pub fn chat_template(dir: &Path) -> Option<String> {
    if let Ok(template) = std::fs::read_to_string(dir.join("chat_template.jinja")) {
        return Some(template);
    }
    let config: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("tokenizer_config.json")).ok()?).ok()?;
    match &config["chat_template"] {
        Value::String(t) => Some(t.clone()),
        Value::Array(named) => named.iter().find(|t| t["name"] == "default")?["template"].as_str().map(String::from),
        _ => None,
    }
}

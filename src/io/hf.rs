//! Import of HuggingFace Llama-family checkpoints (Llama, Mistral, BitNet
//! b1.58 reproductions, ...): `config.json` plus one or more safetensors shards.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde_json::Value;

use super::safetensors::SafeTensors;
use super::TensorSource;
use crate::models::names::{EMBED_TOKENS, LM_HEAD};
use crate::models::{LayerAttention, MoeConfig, TransformerConfig};
use crate::nn::join_path;
use crate::nn::names::WEIGHT;
use crate::nn::RopeScaling;
use crate::quant::HalfMatrix;
use crate::tensor::Tensor;
use crate::tokenizer::{AnyTokenizer, HfBpeTokenizer};
use crate::{bail, Result, TritError};

/// File holding the model hyper-parameters.
pub const CONFIG_FILE: &str = "config.json";
pub const GENERATION_CONFIG_FILE: &str = "generation_config.json";
pub const TOKENIZER_FILE: &str = "tokenizer.json";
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
}

impl HfModel {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let raw: Value = serde_json::from_str(&std::fs::read_to_string(dir.join(CONFIG_FILE))?)?;
        let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
            .collect();
        paths.sort();
        if paths.is_empty() {
            return Err(TritError::format_at(&dir, "no .safetensors files"));
        }
        let shards = paths.iter().map(SafeTensors::open).collect::<Result<Vec<_>>>()?;
        let index = shards.iter().enumerate().flat_map(|(i, s)| s.names().map(move |n| (n.to_string(), i))).collect::<HashMap<_, _>>();
        let config = config_from_hf(&raw, index.contains_key(&Self::hf_name(&join_path(LM_HEAD, WEIGHT))))?;
        Ok(Self { dir, shards, index, config })
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }

    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    /// Shard and HuggingFace name holding the trit parameter `name`.
    fn locate(&self, name: &str) -> Option<(&SafeTensors, String)> {
        // Some architectures (Maple) call the token embedding `word_embeddings`.
        let aliases = [Self::hf_name(name), Self::hf_name(&name.replacen(EMBED_TOKENS, "word_embeddings", 1))];
        aliases.into_iter().find_map(|hf| self.index.get(&hf).map(|&shard| (&self.shards[shard], hf)))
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

impl TensorSource for HfModel {
    fn describe(&self) -> String {
        format!("HuggingFace model at {}", self.dir.display())
    }

    fn dense(&self, name: &str) -> Option<Result<Tensor>> {
        let (shard, hf) = self.locate(name)?;
        Some(shard.tensor(&hf))
    }

    fn half(&self, name: &str) -> Option<Result<HalfMatrix>> {
        let (shard, hf) = self.locate(name)?;
        shard.half(&hf)
    }
}

impl HfModel {
    /// The directory's `tokenizer.json`, if any, ending text at the model's
    /// end-of-sequence token (`generation_config.json`, else `config.json`;
    /// the first of a list).
    pub fn tokenizer(&self) -> Result<Option<AnyTokenizer>> {
        let path = self.dir.join(TOKENIZER_FILE);
        if !path.exists() {
            return Ok(None);
        }
        let tok = HfBpeTokenizer::from_tokenizer_json(&std::fs::read_to_string(&path)?)?;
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

/// Map a HuggingFace `config.json` onto [`TransformerConfig`].
pub fn config_from_hf(v: &Value, has_lm_head: bool) -> Result<TransformerConfig> {
    let req = |k: &str| v[k].as_u64().map(|x| x as usize).ok_or_else(|| TritError::format(format!("config.json: missing '{k}'")));
    let opt = |k: &str| v[k].as_u64().map(|x| x as usize);
    let hidden = req("hidden_size")?;
    let heads = req("num_attention_heads")?;
    if v["attention_bias"].as_bool() == Some(true) || v["mlp_bias"].as_bool() == Some(true) {
        bail!(Config, "models with projection biases are not supported");
    }
    let layer_types = v["layer_types"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(|t| match t {
            "full_attention" => Ok(LayerAttention::Full),
            "sliding_attention" => Ok(LayerAttention::Sliding),
            other => Err(TritError::config(format!(
                "layers of type '{other}' (hybrid linear-attention models such as Qwen3.5) are not supported"
            ))),
        })
        .collect::<Result<Vec<_>>>()?;
    let sliding = layer_types.contains(&LayerAttention::Sliding);
    let architectures: Vec<&str> = v["architectures"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    let model_type = v["model_type"].as_str().unwrap_or_default();
    let is = |name: &str| {
        model_type.starts_with(&name.to_lowercase()) || architectures.iter().any(|a| a.starts_with(name) && a.ends_with("ForCausalLM"))
    };
    // Other sliding-window families (Gemma, Cohere, ...) differ in more than the window.
    if sliding && !(is("Maple") || is("Qwen2") || is("Qwen3")) {
        bail!(Config, "sliding-window attention is supported for Maple and Qwen2/Qwen3 models only");
    }
    // HF v5 nests RoPE settings in `rope_parameters`; older configs use `rope_theta` + `rope_scaling`.
    let rope = if v["rope_parameters"].is_object() { &v["rope_parameters"] } else { &v["rope_scaling"] };
    let theta = v["rope_theta"].as_f64().or(rope["rope_theta"].as_f64());
    // BitNet checkpoints were trained with per-token int8 activations; other
    // models only have ternary weights (if any), and per-block scales keep
    // their activation outliers.
    let bitnet = v["quantization_config"]["quant_method"].as_str() == Some("bitnet")
        || architectures.iter().chain([&model_type]).any(|a| a.to_ascii_lowercase().contains("bitnet"))
        || v["input_bits"].as_u64() == Some(8);
    let cfg = TransformerConfig {
        vocab_size: req("vocab_size")?,
        hidden_size: hidden,
        intermediate_size: req("intermediate_size")?,
        num_layers: req("num_hidden_layers")?,
        num_heads: heads,
        num_kv_heads: opt("num_key_value_heads").unwrap_or(heads),
        head_dim: opt("head_dim").unwrap_or_else(|| TransformerConfig::default_head_dim(hidden, heads)),
        max_seq_len: opt("max_position_embeddings").unwrap_or(2048).min(MAX_IMPORTED_CONTEXT),
        rope_theta: theta.map_or(TransformerConfig::DEFAULTS.rope_theta, |x| x as f32),
        rope_scaling: rope_scaling_from_hf(rope, v["max_position_embeddings"].as_u64())?,
        qk_norm: is("Qwen3") || v["use_qk_norm"].as_bool() == Some(true),
        activation_blocks: !bitnet,
        rotary_fraction: v["partial_rotary_factor"].as_f64().or(rope["partial_rotary_factor"].as_f64()).map_or(1.0, |f| f as f32),
        // trit's window counts the keys before the query (Maple's flash-attention
        // `window_size = (w, 0)`); HuggingFace's mask includes the query in `w`.
        sliding_window: if sliding {
            Some(if is("Maple") { req("sliding_window")? } else { req("sliding_window")?.saturating_sub(1) })
        } else {
            None
        },
        layer_types: if sliding { layer_types } else { Vec::new() },
        nope_full_attention: v["nope_on_global_attention"].as_bool() == Some(true),
        // Maple's experts clamp their gate and up projections to ±7 (fixed in its modelling code).
        mlp_clamp: is("Maple").then_some(7.0),
        moe: moe_from_hf(v)?,
        norm_eps: v["rms_norm_eps"].as_f64().map_or(TransformerConfig::DEFAULTS.norm_eps, |x| x as f32),
        // A checkpoint without an output head can only be used with tied embeddings.
        tie_embeddings: !has_lm_head || v["tie_word_embeddings"].as_bool().unwrap_or(false),
        ..TransformerConfig::DEFAULTS
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Mixture-of-experts settings (Qwen3-MoE / Maple naming), if the model has experts.
fn moe_from_hf(v: &Value) -> Result<Option<MoeConfig>> {
    let Some(num_experts) = v["num_experts"].as_u64().filter(|&n| n > 0) else { return Ok(None) };
    if v["num_shared_experts"].as_u64().unwrap_or(0) > 0 || v["shared_expert_intermediate_size"].as_u64().unwrap_or(0) > 0 {
        bail!(Config, "mixture-of-experts models with shared experts are not supported");
    }
    if v["decoder_sparse_step"].as_u64().unwrap_or(1) != 1 || v["mlp_only_layers"].as_array().is_some_and(|l| !l.is_empty()) {
        bail!(Config, "mixing dense and expert layers is not supported");
    }
    if v["moe_router_enable_expert_bias"].as_bool() == Some(true) {
        bail!(Config, "expert routing biases are not supported");
    }
    let field = |k: &str| v[k].as_u64().map(|x| x as usize).ok_or_else(|| TritError::format(format!("config.json: missing '{k}'")));
    Ok(Some(MoeConfig {
        num_experts: num_experts as usize,
        experts_per_token: field("num_experts_per_tok")?,
        expert_intermediate_size: field("moe_intermediate_size")?,
        normalize_weights: v["norm_topk_prob"].as_bool().unwrap_or(false),
    }))
}

/// RoPE scaling of a HuggingFace `rope_scaling` / `rope_parameters` object.
fn rope_scaling_from_hf(rope: &Value, max_positions: Option<u64>) -> Result<Option<RopeScaling>> {
    let kind = rope["rope_type"].as_str().or(rope["type"].as_str()).unwrap_or("default");
    match kind {
        "default" => Ok(None),
        "yarn" => {
            let original = rope["original_max_position_embeddings"]
                .as_u64()
                .ok_or_else(|| TritError::format("config.json: YaRN needs 'original_max_position_embeddings'"))?;
            let factor =
                rope["factor"].as_f64().map(|f| f as f32).or_else(|| max_positions.map(|m| m as f32 / original as f32)).unwrap_or(1.0);
            let RopeScaling::Yarn { mut attention_factor, .. } = RopeScaling::yarn(factor, original as usize);
            let mscale = |m: f64| if factor <= 1.0 { 1.0 } else { 0.1 * m as f32 * factor.ln() + 1.0 };
            if let Some(a) = rope["attention_factor"].as_f64() {
                attention_factor = a as f32;
            } else if let (Some(m), Some(all)) = (rope["mscale"].as_f64(), rope["mscale_all_dim"].as_f64()) {
                if m != 0.0 && all != 0.0 {
                    attention_factor = mscale(m) / mscale(all);
                }
            }
            Ok(Some(RopeScaling::Yarn {
                factor,
                original_max_positions: original as usize,
                beta_fast: rope["beta_fast"].as_f64().map_or(32.0, |b| b as f32),
                beta_slow: rope["beta_slow"].as_f64().map_or(1.0, |b| b as f32),
                attention_factor,
                truncate: rope["truncate"].as_bool().unwrap_or(true),
            }))
        }
        other => bail!(Config, "RoPE scaling '{other}' is not supported"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llama_config_mapping() {
        let v: Value = serde_json::json!({
            "hidden_size": 64, "intermediate_size": 176, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 100,
            "max_position_embeddings": 131072, "rope_theta": 500000.0, "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false
        });
        let c = config_from_hf(&v, true).unwrap();
        assert_eq!((c.head_dim, c.num_kv_heads, c.max_seq_len), (16, 2, MAX_IMPORTED_CONTEXT));
        assert!(!c.tie_embeddings && !c.qk_norm && c.rope_scaling.is_none() && c.activation_blocks);
        assert!(config_from_hf(&v, false).unwrap().tie_embeddings);
    }

    #[test]
    fn qwen3_config_mapping() {
        let mut v: Value = serde_json::json!({
            "architectures": ["Qwen3ForCausalLM"], "hidden_size": 64, "intermediate_size": 176, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32, "vocab_size": 100,
            "max_position_embeddings": 32768, "rope_theta": 1000000.0,
            "rope_scaling": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 8192},
            "layer_types": ["full_attention", "full_attention"]
        });
        let c = config_from_hf(&v, true).unwrap();
        assert!(c.qk_norm && c.activation_blocks && c.head_dim == 32);
        let bitnet = serde_json::json!({"architectures": ["BitnetForCausalLM"], "hidden_size": 64, "intermediate_size": 176,
            "num_hidden_layers": 2, "num_attention_heads": 4, "vocab_size": 100, "input_bits": 8});
        assert!(!config_from_hf(&bitnet, true).unwrap().activation_blocks);
        let Some(RopeScaling::Yarn { factor, original_max_positions, attention_factor, .. }) = c.rope_scaling else { panic!() };
        assert_eq!((factor, original_max_positions), (4.0, 8192));
        assert!((attention_factor - (0.1 * 4f32.ln() + 1.0)).abs() < 1e-6);
        v["layer_types"] = serde_json::json!(["linear_attention", "full_attention"]);
        assert!(config_from_hf(&v, true).is_err());
        // HuggingFace's window includes the query; trit's counts keys before it.
        (v["layer_types"], v["sliding_window"]) = (serde_json::json!(["sliding_attention", "full_attention"]), serde_json::json!(4096));
        assert_eq!(config_from_hf(&v, true).unwrap().sliding_window, Some(4095));
        v["architectures"] = serde_json::json!(["Gemma3ForCausalLM"]);
        assert!(config_from_hf(&v, true).is_err());
    }
}

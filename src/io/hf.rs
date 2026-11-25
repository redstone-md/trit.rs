//! Import of HuggingFace Llama-family checkpoints (Llama, Mistral, BitNet
//! b1.58 reproductions, ...): `config.json` plus one or more safetensors shards.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde_json::Value;

use super::safetensors::SafeTensors;
use super::TensorSource;
use crate::models::names::LM_HEAD;
use crate::models::TransformerConfig;
use crate::nn::join_path;
use crate::nn::names::WEIGHT;
use crate::quant::HalfMatrix;
use crate::tensor::Tensor;
use crate::{bail, Result, TritError};

/// File holding the model hyper-parameters.
pub const CONFIG_FILE: &str = "config.json";
/// Prefix of decoder tensors in HuggingFace checkpoints.
const MODEL_PREFIX: &str = "model.";

/// Longest context for which rotary tables are precomputed on import.
const MAX_IMPORTED_CONTEXT: usize = 8192;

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
        let hf = Self::hf_name(name);
        let shard = *self.index.get(&hf)?;
        Some((&self.shards[shard], hf))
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

/// Map a HuggingFace `config.json` onto [`TransformerConfig`].
pub fn config_from_hf(v: &Value, has_lm_head: bool) -> Result<TransformerConfig> {
    let req = |k: &str| v[k].as_u64().map(|x| x as usize).ok_or_else(|| TritError::format(format!("config.json: missing '{k}'")));
    let opt = |k: &str| v[k].as_u64().map(|x| x as usize);
    let hidden = req("hidden_size")?;
    let heads = req("num_attention_heads")?;
    if v["attention_bias"].as_bool() == Some(true) || v["mlp_bias"].as_bool() == Some(true) {
        bail!(Config, "models with projection biases are not supported");
    }
    let cfg = TransformerConfig {
        vocab_size: req("vocab_size")?,
        hidden_size: hidden,
        intermediate_size: req("intermediate_size")?,
        num_layers: req("num_hidden_layers")?,
        num_heads: heads,
        num_kv_heads: opt("num_key_value_heads").unwrap_or(heads),
        head_dim: opt("head_dim").unwrap_or_else(|| TransformerConfig::default_head_dim(hidden, heads)),
        max_seq_len: opt("max_position_embeddings").unwrap_or(2048).min(MAX_IMPORTED_CONTEXT),
        rope_theta: v["rope_theta"].as_f64().map_or(TransformerConfig::DEFAULTS.rope_theta, |x| x as f32),
        norm_eps: v["rms_norm_eps"].as_f64().map_or(TransformerConfig::DEFAULTS.norm_eps, |x| x as f32),
        // A checkpoint without an output head can only be used with tied embeddings.
        tie_embeddings: !has_lm_head || v["tie_word_embeddings"].as_bool().unwrap_or(false),
        ..TransformerConfig::DEFAULTS
    };
    cfg.validate()?;
    Ok(cfg)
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
        assert!(!c.tie_embeddings);
        assert!(config_from_hf(&v, false).unwrap().tie_embeddings);
    }
}

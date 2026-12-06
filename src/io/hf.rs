//! Import of HuggingFace Llama-family checkpoints (Llama, Mistral, BitNet
//! b1.58 reproductions, ...): `config.json` plus one or more safetensors shards.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde_json::Value;

use super::mlx::{MlxMatrix, MlxQuant};
use super::safetensors::SafeTensors;
use super::TensorSource;
use crate::image::ImageProcessorConfig;
use crate::models::names::{EMBED_TOKENS, LM_HEAD, NORM};
use crate::models::{
    ActivationKind, AttentionOverride, LayerAttention, LinearAttentionConfig, MoeConfig, Routing, TransformerConfig, VisionActivation,
    VisionConfig,
};
use crate::nn::join_path;
use crate::nn::names::WEIGHT;
use crate::nn::{Mrope, RopeScaling};
use crate::quant::{HalfMatrix, PackedTernary, TernaryLayout};
use crate::tensor::Tensor;
use crate::tokenizer::{AnyTokenizer, HfBpeTokenizer};
use crate::{bail, Result, TritError};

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
    /// MLX affine quantisation of the checkpoint (`quantization` in its config).
    mlx: Option<MlxQuant>,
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
        let mut config = config_from_hf(text, has_lm_head)?;
        // Vision-language checkpoints: the tower is imported when its weights are there.
        if let Some(prefix) = VISION_PREFIXES.iter().find(|p| has(&format!("{p}patch_embed"))) {
            config.vision = vision_from_hf(&raw, &dir)?;
            if config.vision.is_none() {
                eprintln!("warning: ignoring the vision tower ({prefix}*): config.json has no vision_config");
            }
            config.validate()?;
        }
        // Folded PrismML packs rotate the inputs of listed weights (signs stored
        // next to them); the block size comes from the pack's Hadamard manifest.
        if let Some(file) = raw["hadamard_config"].as_str() {
            let manifest: Value = serde_json::from_str(&std::fs::read_to_string(dir.join(file))?)?;
            if manifest["prism.hadamard.transform"].as_str() != Some("normalized-sylvester-walsh-hadamard")
                || manifest["prism.hadamard.axis"].as_str() != Some("input-last-dimension")
            {
                bail!(Config, "unsupported Hadamard manifest {file}");
            }
            config.hadamard_block = manifest["prism.hadamard.block_size"].as_u64().map(|b| b as usize);
        }
        let model_type = text["model_type"].as_str().unwrap_or_default();
        let q = &raw["quantization"];
        let mlx = MlxQuant::parse(q)?;
        let mlx_overrides = match q.as_object() {
            Some(entries) if mlx.is_some() => entries
                .iter()
                .filter(|(_, v)| v.is_object())
                .map(|(name, v)| Ok((name.clone(), MlxQuant::parse(v)?.unwrap_or(mlx.expect("checked above")))))
                .collect::<Result<_>>()?,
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
            mlx,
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
        // Some architectures (Maple) call the token embedding `word_embeddings`.
        let aliases = [self.full_name(name), self.full_name(&name.replacen(EMBED_TOKENS, "word_embeddings", 1))];
        aliases.into_iter().find_map(find)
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

    /// MLX-quantised matrices that are ternary in 128-column groups (codes
    /// 0..=2 with `bias = -scale`, as PrismML's ternary Bonsai) pack losslessly.
    fn packed(&self, name: &str) -> Option<Result<PackedTernary>> {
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
    // Multimodal configs (Gemma 4, Qwen-VL) nest the language model in `text_config`.
    let v = if v["text_config"].is_object() { &v["text_config"] } else { v };
    let req = |k: &str| v[k].as_u64().map(|x| x as usize).ok_or_else(|| TritError::format(format!("config.json: missing '{k}'")));
    let opt = |k: &str| v[k].as_u64().map(|x| x as usize);
    let hidden = req("hidden_size")?;
    let heads = req("num_attention_heads")?;
    if v["mlp_bias"].as_bool() == Some(true) {
        bail!(Config, "models with MLP biases are not supported");
    }
    let layer_types = v["layer_types"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(|t| match t {
            "full_attention" => Ok(LayerAttention::Full),
            "sliding_attention" => Ok(LayerAttention::Sliding),
            "linear_attention" if v["linear_num_key_heads"].is_u64() => Ok(LayerAttention::Linear),
            other => Err(TritError::config(format!("layers of type '{other}' are not supported"))),
        })
        .collect::<Result<Vec<_>>>()?;
    let sliding = layer_types.contains(&LayerAttention::Sliding);
    let linear = layer_types.contains(&LayerAttention::Linear);
    let architectures: Vec<&str> = v["architectures"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    let model_type = v["model_type"].as_str().unwrap_or_default();
    let is = |name: &str| {
        model_type.starts_with(&name.to_lowercase()) || architectures.iter().any(|a| a.starts_with(name) && a.ends_with("ForCausalLM"))
    };
    let gemma4 = is("Gemma4") || model_type.starts_with("gemma4");
    let glm = model_type.starts_with("glm") || architectures.iter().any(|a| a.starts_with("Glm"));
    if v["attention_bias"].as_bool() == Some(true) && !glm {
        bail!(Config, "projection biases are only supported for GLM attention (q/k/v)");
    }
    // Other sliding-window families (Gemma, Cohere, ...) differ in more than the window.
    if sliding && !(is("Maple") || is("Qwen2") || is("Qwen3") || gemma4) {
        bail!(Config, "sliding-window attention is supported for Maple, Qwen2/Qwen3 and Gemma 4 models only");
    }
    // HF v5 nests RoPE settings in `rope_parameters`; older configs use `rope_theta` + `rope_scaling`.
    let rope = if v["rope_parameters"].is_object() { &v["rope_parameters"] } else { &v["rope_scaling"] };
    let theta = v["rope_theta"].as_f64().or(rope["rope_theta"].as_f64()).or(rope["sliding_attention"]["rope_theta"].as_f64());
    // BitNet checkpoints were trained with per-token int8 activations; other
    // models only have ternary weights (if any), and per-block scales keep
    // their activation outliers.
    let bitnet = v["quantization_config"]["quant_method"].as_str() == Some("bitnet")
        || architectures.iter().chain([&model_type]).any(|a| a.to_ascii_lowercase().contains("bitnet"))
        || v["input_bits"].as_u64() == Some(8);
    if gemma4 && v["use_double_wide_mlp"].as_bool() == Some(true) {
        bail!(Config, "double-wide MLP is not supported");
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
        activation: if v["hidden_activation"].as_str().is_some_and(|a| a.starts_with("gelu")) {
            ActivationKind::Gelu
        } else {
            ActivationKind::Silu
        },
        final_logit_softcap: v["final_logit_softcapping"].as_f64().map(|x| x as f32),
        embedding_scale: gemma4.then(|| (hidden as f32).sqrt()),
        attention_scale: gemma4.then_some(1.0),
        sandwich_norms: gemma4,
        layer_scalar: gemma4,
        v_norm: gemma4,
        indexer_types: v["indexer_types"].as_array().map(|types| types.iter().map(|t| t.as_str() != Some("shared")).collect()),
        indexer: v["index_topk"].as_u64().map(|topk| crate::models::IndexerConfig {
            heads: v["index_n_heads"].as_u64().expect("index_n_heads") as usize,
            head_dim: v["index_head_dim"].as_u64().expect("index_head_dim") as usize,
            topk: topk as usize,
        }),
        mla: v["kv_lora_rank"].as_u64().filter(|&r| r > 0).map(|kv| crate::models::MlaConfig {
            q_lora_rank: v["q_lora_rank"].as_u64().unwrap_or(0) as usize,
            kv_lora_rank: kv as usize,
            qk_nope_head_dim: v["qk_nope_head_dim"].as_u64().expect("qk_nope_head_dim") as usize,
            qk_rope_head_dim: v["qk_rope_head_dim"].as_u64().expect("qk_rope_head_dim") as usize,
            v_head_dim: v["v_head_dim"].as_u64().expect("v_head_dim") as usize,
        }),
        full_attention: if gemma4 {
            let full_rope = &rope["full_attention"];
            Some(AttentionOverride {
                num_kv_heads: opt("num_global_key_value_heads").unwrap_or(heads),
                head_dim: opt("global_head_dim").unwrap_or_else(|| TransformerConfig::default_head_dim(hidden, heads)),
                k_eq_v: v["attention_k_eq_v"].as_bool().unwrap_or(false),
                rope_theta: full_rope["rope_theta"].as_f64().map(|x| x as f32),
                rotary_fraction: full_rope["partial_rotary_factor"].as_f64().map(|x| x as f32),
                rope_proportional: full_rope["rope_type"].as_str() == Some("proportional"),
            })
        } else {
            None
        },
        rope_theta: theta.map_or(TransformerConfig::DEFAULTS.rope_theta, |x| x as f32),
        rope_scaling: rope_scaling_from_hf(rope, v["max_position_embeddings"].as_u64())?,
        qk_norm: is("Qwen3") || gemma4 || v["use_qk_norm"].as_bool() == Some(true),
        activation_blocks: !bitnet,
        rotary_fraction: v["partial_rotary_factor"].as_f64().or(rope["partial_rotary_factor"].as_f64()).map_or(1.0, |f| f as f32),
        // trit's window counts the keys before the query (Maple's flash-attention
        // `window_size = (w, 0)`); HuggingFace's mask includes the query in `w`.
        sliding_window: if sliding {
            Some(if is("Maple") { req("sliding_window")? } else { req("sliding_window")?.saturating_sub(1) })
        } else {
            None
        },
        layer_types: if sliding || linear { layer_types } else { Vec::new() },
        mrope: rope["mrope_section"]
            .as_array()
            .map(|s| -> Result<Mrope> {
                let section: Vec<usize> = s.iter().filter_map(Value::as_u64).map(|x| x as usize).collect();
                let section =
                    section.try_into().map_err(|_| TritError::config(format!("config.json: mrope_section {s:?} must hold 3 sizes")))?;
                Ok(Mrope { section, interleaved: rope["mrope_interleaved"].as_bool().unwrap_or(false) })
            })
            .transpose()?,
        linear_attention: if linear { Some(linear_attention_from_hf(v)?) } else { None },
        attn_output_gate: v["attn_output_gate"].as_bool() == Some(true),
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

/// The vision tower of a vision-language `config.json` (`vision_config` and
/// the image token ids at the top level) with the image preprocessing of
/// the directory's `preprocessor_config.json` (Qwen3.5's when missing, as in
/// the MLX packs of Ternary-Bonsai 2.5).
fn vision_from_hf(raw: &Value, dir: &Path) -> Result<Option<VisionConfig>> {
    let v = &raw["vision_config"];
    if !v.is_object() {
        return Ok(None);
    }
    let field = |k: &str| v[k].as_u64().map(|x| x as usize).ok_or_else(|| TritError::format(format!("vision_config: missing '{k}'")));
    let token = |k: &str| raw[k].as_u64().map(|x| x as u32).ok_or_else(|| TritError::format(format!("config.json: missing '{k}'")));
    if v["deepstack_visual_indexes"].as_array().is_some_and(|d| !d.is_empty()) {
        bail!(Config, "vision towers with deepstack mergers are not supported");
    }
    let act = v["hidden_act"].as_str().unwrap_or("gelu_pytorch_tanh");
    let hidden_act =
        VisionActivation::from_hf(act).ok_or_else(|| TritError::config(format!("vision activation '{act}' is not supported")))?;
    let preprocessing = match std::fs::read_to_string(dir.join(PREPROCESSOR_CONFIG_FILE)) {
        Ok(text) => ImageProcessorConfig::from_hf(&serde_json::from_str(&text)?),
        Err(_) => ImageProcessorConfig::default(),
    };
    let rope = &v["rope_parameters"];
    let config = VisionConfig {
        depth: field("depth")?,
        hidden_size: field("hidden_size")?,
        intermediate_size: field("intermediate_size")?,
        num_heads: field("num_heads")?,
        in_channels: v["in_channels"].as_u64().map_or(3, |x| x as usize),
        patch_size: field("patch_size")?,
        temporal_patch_size: v["temporal_patch_size"].as_u64().map_or(2, |x| x as usize),
        spatial_merge_size: v["spatial_merge_size"].as_u64().map_or(2, |x| x as usize),
        out_hidden_size: field("out_hidden_size")?,
        num_position_embeddings: field("num_position_embeddings")?,
        hidden_act,
        rope_theta: rope["rope_theta"].as_f64().map_or(10_000.0, |t| t as f32),
        image_token_id: token("image_token_id")?,
        vision_start_token_id: token("vision_start_token_id")?,
        vision_end_token_id: token("vision_end_token_id")?,
        preprocessing,
    };
    config.validate()?;
    Ok(Some(config))
}

/// Gated DeltaNet shape (Qwen3.5 / Qwen3-Next naming).
fn linear_attention_from_hf(v: &Value) -> Result<LinearAttentionConfig> {
    let field = |k: &str| v[k].as_u64().map(|x| x as usize).ok_or_else(|| TritError::format(format!("config.json: missing '{k}'")));
    if v["hidden_act"].as_str().is_some_and(|a| a != "silu") {
        bail!(Config, "linear attention with activation '{}' is not supported", v["hidden_act"]);
    }
    Ok(LinearAttentionConfig {
        key_heads: field("linear_num_key_heads")?,
        value_heads: field("linear_num_value_heads")?,
        key_dim: field("linear_key_head_dim")?,
        value_dim: field("linear_value_head_dim")?,
        conv_kernel: field("linear_conv_kernel_dim")?,
    })
}

/// Mixture-of-experts settings (Qwen3-MoE / Maple / DeepSeek-GLM naming), if the model has experts.
fn moe_from_hf(v: &Value) -> Result<Option<MoeConfig>> {
    // DeepSeek/GLM-5 name the routed experts `n_routed_experts`; Qwen/GLM-4.x use `num_experts`.
    let count = v["num_experts"].as_u64().or(v["n_routed_experts"].as_u64());
    let Some(num_experts) = count.filter(|&n| n > 0) else { return Ok(None) };
    if v["decoder_sparse_step"].as_u64().unwrap_or(1) != 1 || v["mlp_only_layers"].as_array().is_some_and(|l| !l.is_empty()) {
        bail!(Config, "mixing dense and expert layers within the stack is not supported (only dense first layers)");
    }
    let field = |k: &str| v[k].as_u64().map(|x| x as usize).ok_or_else(|| TritError::format(format!("config.json: missing '{k}'")));
    // DeepSeek/GLM: `n_shared_experts` expert-sized MLPs always on; sigmoid
    // scoring with the aux-loss-free correction bias.
    let shared = v["n_shared_experts"].as_u64().unwrap_or(0) as usize * field("moe_intermediate_size")?;
    // DeepSeek-V3 writes scoring_func explicitly; GLM-4.7/5 imply the same
    // aux-loss-free sigmoid routing through `topk_method = "noaux_tc"`.
    let sigmoid = v["scoring_func"].as_str() == Some("sigmoid") || v["topk_method"].as_str() == Some("noaux_tc");
    if sigmoid && v["moe_router_enable_expert_bias"].as_bool() == Some(false) {
        bail!(Config, "sigmoid routing without a correction bias is not supported");
    }
    Ok(Some(MoeConfig {
        num_experts: num_experts as usize,
        experts_per_token: field("num_experts_per_tok")?,
        expert_intermediate_size: field("moe_intermediate_size")?,
        normalize_weights: v["norm_topk_prob"].as_bool().unwrap_or(false),
        routing: if sigmoid { Routing::Sigmoid } else { Routing::Softmax },
        dense_layers: v["first_k_dense_replace"].as_u64().map_or(0, |x| x as usize),
        shared_intermediate_size: shared,
        routed_scaling_factor: v["routed_scaling_factor"].as_f64().map_or(1.0, |x| x as f32),
        n_group: v["n_group"].as_u64().unwrap_or(0) as usize,
        topk_group: v["topk_group"].as_u64().unwrap_or(0) as usize,
    }))
}

/// RoPE scaling of a HuggingFace `rope_scaling` / `rope_parameters` object.
fn rope_scaling_from_hf(rope: &Value, max_positions: Option<u64>) -> Result<Option<RopeScaling>> {
    let kind = rope["rope_type"].as_str().or(rope["type"].as_str()).unwrap_or("default");
    // Gemma 4 nests per-layer-type settings; its sliding layers use plain RoPE.
    if rope["sliding_attention"].is_object() || matches!(kind, "proportional") {
        return Ok(None);
    }
    match kind {
        // M-RoPE (`mrope_section`) is read separately; its frequencies are the default ones.
        "default" | "mrope" => Ok(None),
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
            } else if let Some(all) = rope["mscale_all_dim"].as_f64().filter(|&m| m != 0.0) {
                // DeepSeek/Kimi mscale: the softmax scale is multiplied by
                // mscale², and rope tables carry one mscale each for q and k.
                attention_factor = mscale(all);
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

#[cfg(test)]
mod arch_tests {
    use crate::io::hf::config_from_hf;
    use crate::models::{ActivationKind, LayerAttention, Routing};

    #[test]
    fn gemma4_config_mapping() {
        let layer_types: Vec<&str> = (0..60).map(|i| if (i + 1) % 6 == 0 { "full_attention" } else { "sliding_attention" }).collect();
        let v: serde_json::Value = serde_json::json!({
            "architectures": ["Gemma4ForConditionalGeneration"],
            "text_config": {
            "model_type": "gemma4_text",
                "hidden_size": 5376, "intermediate_size": 21504, "num_hidden_layers": 60,
                "num_attention_heads": 32, "num_key_value_heads": 16, "num_global_key_value_heads": 4,
                "head_dim": 256, "global_head_dim": 512, "vocab_size": 262144,
                "max_position_embeddings": 262144, "rms_norm_eps": 1e-6,
                "hidden_activation": "gelu_pytorch_tanh", "final_logit_softcapping": 30.0,
                "attention_k_eq_v": true, "tie_word_embeddings": true,
                "sliding_window": 1024, "layer_types": layer_types,
                "rope_parameters": {
                    "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
                    "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}
                }
            }
        });
        let c = config_from_hf(&v, false).unwrap();
        assert_eq!(c.activation, ActivationKind::Gelu);
        assert_eq!(c.final_logit_softcap, Some(30.0));
        assert_eq!(c.attention_scale, Some(1.0));
        assert!(c.sandwich_norms && c.v_norm && c.qk_norm);
        assert_eq!(c.embedding_scale, Some((5376f32).sqrt()));
        let o = c.full_attention.expect("hybrid override");
        assert_eq!((o.num_kv_heads, o.head_dim), (4, 512));
        assert!(o.k_eq_v);
        assert!(o.rope_proportional);
        assert!(c.layer_scalar);
        assert_eq!(o.rope_theta, Some(1_000_000.0));
        assert_eq!(o.rotary_fraction, Some(0.25));
        assert_eq!(c.rope_theta, 10_000.0);
        assert_eq!(c.layer_attention(5), LayerAttention::Full);
        assert_eq!(c.layer_attention(4), LayerAttention::Sliding);
        assert_eq!(c.layer_kv_dim(5), 4 * 512);
        assert_eq!(c.layer_kv_dim(4), 16 * 256);
        assert_eq!(c.sliding_window, Some(1023));
        c.validate().unwrap();
    }

    #[test]
    fn glm_moe_config_mapping() {
        let v: serde_json::Value = serde_json::json!({
            "architectures": ["Glm4MoeForCausalLM"], "model_type": "glm4_moe",
            "hidden_size": 4096, "intermediate_size": 10944, "num_hidden_layers": 46,
            "num_attention_heads": 96, "num_key_value_heads": 8, "head_dim": 128,
            "vocab_size": 151552, "max_position_embeddings": 131072,
            "attention_bias": true, "partial_rotary_factor": 0.5, "rope_theta": 1000000.0,
            "num_experts": 128, "num_experts_per_tok": 8, "moe_intermediate_size": 1408,
            "n_shared_experts": 1, "first_k_dense_replace": 1, "scoring_func": "sigmoid",
            "norm_topk_prob": true, "routed_scaling_factor": 2.5
        });
        let c = config_from_hf(&v, true).unwrap();
        let m = c.moe.expect("moe");
        assert_eq!(m.routing, Routing::Sigmoid);
        assert_eq!(m.dense_layers, 1);
        assert_eq!(m.shared_intermediate_size, 1408);
        assert_eq!(m.routed_scaling_factor, 2.5);
        assert_eq!(c.rotary_fraction, 0.5);
        c.validate().unwrap();
    }
}

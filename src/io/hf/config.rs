//! Mapping of HuggingFace `config.json` files onto [`TransformerConfig`].

use std::path::Path;

use serde_json::Value;

use super::{MAX_IMPORTED_CONTEXT, PREPROCESSOR_CONFIG_FILE};
use crate::image::ImageProcessorConfig;
use crate::models::{
    ActivationKind, AttentionOverride, HyperConnectionConfig, LayerAttention, LinearAttentionConfig, LinearKind, MoeConfig, PerLayerInputs,
    Routing, TransformerConfig, VisionActivation, VisionConfig,
};
use crate::nn::{Mrope, RopeScaling};
use crate::{bail, Result, TritError};

/// Map a HuggingFace `config.json` onto [`TransformerConfig`]. Errors do
/// not name the file (`HfModel::open` does).
pub fn config_from_hf(v: &Value, has_lm_head: bool) -> Result<TransformerConfig> {
    // Multimodal configs (Gemma 4, Qwen-VL) nest the language model in `text_config`.
    let v = if v["text_config"].is_object() { &v["text_config"] } else { v };
    let req = |k: &str| v[k].as_u64().map(|x| x as usize).ok_or_else(|| TritError::format(format!("missing '{k}'")));
    let opt = |k: &str| v[k].as_u64().map(|x| x as usize);
    let hidden = req("hidden_size")?;
    let heads = req("num_attention_heads")?;
    if v["mlp_bias"].as_bool() == Some(true) {
        bail!(Config, "models with MLP biases are not supported");
    }
    let layer_types = match kimi_layer_types(v)? {
        Some(types) => types,
        None => v["layer_types"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(|t| match t {
                "full_attention" => Ok(LayerAttention::Full),
                "sliding_attention" => Ok(LayerAttention::Sliding),
                "linear_attention" if v["linear_num_key_heads"].is_u64() || v["linear_attn_config"].is_object() => {
                    Ok(LayerAttention::Linear)
                }
                "deepseek_sparse_attention" if v["index_topk"].is_u64() => Ok(LayerAttention::Full),
                other => Err(TritError::config(format!("layers of type '{other}' are not supported"))),
            })
            .collect::<Result<Vec<_>>>()?,
    };
    let sliding = layer_types.contains(&LayerAttention::Sliding);
    let linear = layer_types.contains(&LayerAttention::Linear);
    let architectures: Vec<&str> = v["architectures"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    let model_type = v["model_type"].as_str().unwrap_or_default();
    let is = |name: &str| {
        model_type.starts_with(&name.to_lowercase()) || architectures.iter().any(|a| a.starts_with(name) && a.ends_with("ForCausalLM"))
    };
    if v["index_kpool"].as_u64().is_some_and(|k| k > 1) && v["index_kpool_always_select_tail"].as_bool() == Some(false) {
        bail!(Config, "a DSA indexer that leaves out the unfinished token group is not supported");
    }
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
    if v["use_bidirectional_attention"].as_str() == Some("all") {
        bail!(Config, "bidirectional attention is not supported");
    }
    if gemma4 && v["enable_moe_block"].as_bool() == Some(true) {
        bail!(Config, "Gemma 4 mixture-of-experts blocks (dense MLP plus routed experts, e.g. 26B-A4B) are not supported");
    }
    let kv_heads = opt("num_key_value_heads").unwrap_or(heads);
    let cfg = TransformerConfig {
        vocab_size: req("vocab_size")?,
        hidden_size: hidden,
        intermediate_size: req("intermediate_size")?,
        num_layers: req("num_hidden_layers")?,
        num_heads: heads,
        num_kv_heads: kv_heads,
        // GLM-5.3-Flash writes the width of its rotary slice, zero.
        head_dim: opt("head_dim").filter(|&d| d > 0).unwrap_or_else(|| TransformerConfig::default_head_dim(hidden, heads)),
        // Kimi Linear only gives the tokenizer's `model_max_length`.
        max_seq_len: opt("max_position_embeddings").or(opt("model_max_length")).unwrap_or(2048).min(MAX_IMPORTED_CONTEXT),
        activation: activation_from_hf(v)?,
        final_logit_softcap: v["final_logit_softcapping"].as_f64().map(|x| x as f32),
        embedding_scale: gemma4.then(|| (hidden as f32).sqrt()),
        attention_scale: gemma4.then_some(1.0),
        sandwich_norms: gemma4,
        layer_scalar: gemma4,
        v_norm: gemma4,
        indexer_types: v["indexer_types"].as_array().map(|types| types.iter().map(|t| t.as_str() != Some("shared")).collect()),
        indexer: opt("index_topk")
            .map(|topk| -> Result<_> {
                Ok(crate::models::IndexerConfig {
                    heads: req("index_n_heads")?,
                    head_dim: req("index_head_dim")?,
                    topk,
                    pool: opt("index_kpool").unwrap_or(1),
                })
            })
            .transpose()?,
        hyper_connections: opt("hc_mult").filter(|_| v["mhc"].as_bool() != Some(false)).map(|streams| HyperConnectionConfig {
            streams,
            sinkhorn_iterations: opt("hc_sinkhorn_iters").unwrap_or(20),
            epsilon: v["hc_eps"].as_f64().map_or(1e-6, |e| e as f32),
            low_rank: 0,
        }),
        mla: opt("kv_lora_rank")
            .filter(|&r| r > 0)
            .map(|kv_lora_rank| -> Result<_> {
                Ok(crate::models::MlaConfig {
                    q_lora_rank: opt("q_lora_rank").unwrap_or(0),
                    kv_lora_rank,
                    qk_nope_head_dim: req("qk_nope_head_dim")?,
                    qk_rope_head_dim: req("qk_rope_head_dim")?,
                    v_head_dim: req("v_head_dim")?,
                })
            })
            .transpose()?,
        full_attention: if gemma4 {
            let full_rope = &rope["full_attention"];
            // Global layers have their own KV head count only with K=V (the
            // E2B/E4B configs leave `num_global_key_value_heads` null).
            let k_eq_v = v["attention_k_eq_v"].as_bool().unwrap_or(false);
            Some(AttentionOverride {
                num_kv_heads: k_eq_v.then(|| opt("num_global_key_value_heads")).flatten().unwrap_or(kv_heads),
                head_dim: opt("global_head_dim").unwrap_or_else(|| TransformerConfig::default_head_dim(hidden, heads)),
                k_eq_v,
                rope_theta: full_rope["rope_theta"].as_f64().map(|x| x as f32),
                rotary_fraction: full_rope["partial_rotary_factor"].as_f64().map(|x| x as f32),
                rope_proportional: full_rope["rope_type"].as_str() == Some("proportional"),
            })
        } else {
            None
        },
        kv_shared_layers: opt("num_kv_shared_layers").unwrap_or(0),
        double_wide_shared_mlp: gemma4 && v["use_double_wide_mlp"].as_bool() == Some(true),
        per_layer_inputs: if gemma4 { per_layer_inputs_from_hf(v) } else { None },
        rope_theta: theta.map_or(TransformerConfig::DEFAULTS.rope_theta, |x| x as f32),
        rope_scaling: rope_scaling_from_hf(rope, v["max_position_embeddings"].as_u64())?,
        qk_norm: is("Qwen3") || gemma4 || v["use_qk_norm"].as_bool() == Some(true),
        activation_blocks: !bitnet,
        sub_norms: is_bitnet_architecture(v),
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
                let section = section.try_into().map_err(|_| TritError::config(format!("mrope_section {s:?} must hold 3 sizes")))?;
                Ok(Mrope { section, interleaved: rope["mrope_interleaved"].as_bool().unwrap_or(false) })
            })
            .transpose()?,
        linear_attention: if linear { Some(linear_attention_from_hf(v)?) } else { None },
        attn_output_gate: v["attn_output_gate"].as_bool() == Some(true),
        nope_full_attention: v["nope_on_global_attention"].as_bool() == Some(true) || v["mla_use_nope"].as_bool() == Some(true),
        // Maple's experts clamp their gate and up projections to ±7 (fixed in its modelling code).
        mlp_clamp: if is("Maple") { Some(7.0) } else { v["swiglu_limit"].as_f64().map(|c| c as f32) },
        moe: moe_from_hf(v)?,
        norm_eps: v["rms_norm_eps"].as_f64().map_or(TransformerConfig::DEFAULTS.norm_eps, |x| x as f32),
        // A checkpoint without an output head can only be used with tied embeddings.
        tie_embeddings: !has_lm_head || v["tie_word_embeddings"].as_bool().unwrap_or(false),
        ..TransformerConfig::DEFAULTS
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Whether the decoder is that of BitNet b1.58 (`BitNetForCausalLM` of
/// `transformers`, `BitnetForCausalLM` of 1bitLLM), which normalises before
/// `o_proj` and `down_proj`; Llama models with BitNet's ternary weights only
/// (Falcon-E, Falcon3-1.58bit) keep their own architecture.
fn is_bitnet_architecture(v: &Value) -> bool {
    let named = |a: &Value| a.as_str().is_some_and(|a| a.eq_ignore_ascii_case("BitNetForCausalLM"));
    v["model_type"] == "bitnet" || v["architectures"].as_array().is_some_and(|a| a.iter().any(named))
}

/// The gate activation of the MLPs: Gemma calls it `hidden_activation`,
/// next to a `hidden_act` that its code ignores.
fn activation_from_hf(v: &Value) -> Result<ActivationKind> {
    match v["hidden_activation"].as_str().or(v["hidden_act"].as_str()) {
        Some(name) => ActivationKind::from_hf(name).ok_or_else(|| TritError::config(format!("activation '{name}' is not supported"))),
        // What `BitNetConfig` defaults to.
        None if v["model_type"] == "bitnet" => Ok(ActivationKind::Relu2),
        None => Ok(ActivationKind::Silu),
    }
}

/// The vision tower of a vision-language `config.json` (`vision_config` and
/// the image token ids at the top level), with the default image
/// preprocessing (see [`preprocessing_from_hf`]). Errors do not name the
/// file, as those of [`config_from_hf`].
pub(super) fn vision_from_hf(raw: &Value) -> Result<Option<VisionConfig>> {
    let v = &raw["vision_config"];
    if !v.is_object() {
        return Ok(None);
    }
    let field = |k: &str| v[k].as_u64().map(|x| x as usize).ok_or_else(|| TritError::format(format!("vision_config: missing '{k}'")));
    let token = |k: &str| raw[k].as_u64().map(|x| x as u32).ok_or_else(|| TritError::format(format!("missing '{k}'")));
    if v["deepstack_visual_indexes"].as_array().is_some_and(|d| !d.is_empty()) {
        bail!(Config, "vision towers with deepstack mergers are not supported");
    }
    let act = v["hidden_act"].as_str().unwrap_or("gelu_pytorch_tanh");
    let hidden_act =
        VisionActivation::from_hf(act).ok_or_else(|| TritError::config(format!("vision activation '{act}' is not supported")))?;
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
        preprocessing: ImageProcessorConfig::default(),
    };
    config.validate()?;
    Ok(Some(config))
}

/// The image preprocessing of the directory's `preprocessor_config.json`
/// (Qwen3.5's when missing, as in the MLX packs of Ternary-Bonsai 2.5).
pub(super) fn preprocessing_from_hf(dir: &Path) -> Result<ImageProcessorConfig> {
    let path = dir.join(PREPROCESSOR_CONFIG_FILE);
    Ok(match std::fs::read_to_string(&path) {
        Ok(text) => ImageProcessorConfig::from_hf(&serde_json::from_str(&text).map_err(|e| TritError::from(e).at(&path))?),
        Err(_) => ImageProcessorConfig::default(),
    })
}

/// Per-layer inputs of Gemma 4 (E2B/E4B), with `transformers`' defaults for
/// absent keys: a width of 256 and a vocabulary of 262144.
fn per_layer_inputs_from_hf(v: &Value) -> Option<PerLayerInputs> {
    let width = v.get("hidden_size_per_layer_input").map_or(Some(256), Value::as_u64).unwrap_or(0) as usize;
    let vocab_size = v["vocab_size_per_layer_input"].as_u64().unwrap_or(262_144) as usize;
    (width > 0).then_some(PerLayerInputs { width, vocab_size })
}

/// Attention of every layer of a Kimi Linear `config.json`: KDA on the
/// layers listed (counting from one) in `linear_attn_config.kda_layers`,
/// MLA on the others. `None` for other models (GLM-5.3-Flash has
/// `layer_types` beside such a list, which counts from zero).
fn kimi_layer_types(v: &Value) -> Result<Option<Vec<LayerAttention>>> {
    if v["layer_types"].is_array() {
        return Ok(None);
    }
    let Some(kda) = v["linear_attn_config"]["kda_layers"].as_array() else { return Ok(None) };
    let kda: Vec<u64> = kda.iter().filter_map(Value::as_u64).collect();
    let layers = v["num_hidden_layers"].as_u64().ok_or_else(|| TritError::format("missing 'num_hidden_layers'"))?;
    if kda.iter().any(|&l| l == 0 || l > layers) {
        bail!(Config, "linear_attn_config.kda_layers {kda:?} must count layers from 1 to {layers}");
    }
    Ok(Some((1..=layers).map(|l| if kda.contains(&l) { LayerAttention::Linear } else { LayerAttention::Full }).collect()))
}

/// Shape of the linear-attention layers: Gated DeltaNet (Qwen3.5 /
/// Qwen3-Next naming) or KDA (Kimi Linear's `linear_attn_config`).
fn linear_attention_from_hf(v: &Value) -> Result<LinearAttentionConfig> {
    let field = |v: &Value, k: &str| v[k].as_u64().map(|x| x as usize).ok_or_else(|| TritError::format(format!("missing '{k}'")));
    if v["hidden_act"].as_str().is_some_and(|a| a != "silu") {
        bail!(Config, "linear attention with activation '{}' is not supported", v["hidden_act"]);
    }
    let kimi = &v["linear_attn_config"];
    if kimi.is_object() {
        // One head count and width for queries, keys and values alike.
        let (heads, dim) = (field(kimi, "num_heads")?, field(kimi, "head_dim")?);
        return Ok(LinearAttentionConfig {
            key_heads: heads,
            value_heads: heads,
            key_dim: dim,
            value_dim: dim,
            conv_kernel: field(kimi, "short_conv_kernel_size")?,
            kind: LinearKind::Kda,
            gate_lower_bound: kimi["gate_lower_bound"].as_f64().map(|b| b as f32),
            sigmoid_gate: false,
        });
    }
    Ok(LinearAttentionConfig {
        key_heads: field(v, "linear_num_key_heads")?,
        value_heads: field(v, "linear_num_value_heads")?,
        key_dim: field(v, "linear_key_head_dim")?,
        value_dim: field(v, "linear_value_head_dim")?,
        conv_kernel: field(v, "linear_conv_kernel_dim")?,
        kind: LinearKind::GatedDeltaNet,
        gate_lower_bound: None,
        sigmoid_gate: false,
    })
}

/// Mixture-of-experts settings (Qwen3-MoE / Maple / DeepSeek-GLM / Kimi
/// naming), if the model has experts.
fn moe_from_hf(v: &Value) -> Result<Option<MoeConfig>> {
    // DeepSeek/GLM-5 name the routed experts `n_routed_experts`; Qwen/GLM-4.x use `num_experts`.
    let count = v["num_experts"].as_u64().or(v["n_routed_experts"].as_u64());
    let Some(num_experts) = count.filter(|&n| n > 0) else { return Ok(None) };
    if v["decoder_sparse_step"].as_u64().unwrap_or(1) != 1
        || v["moe_layer_freq"].as_u64().unwrap_or(1) != 1
        || v["mlp_only_layers"].as_array().is_some_and(|l| !l.is_empty())
    {
        bail!(Config, "mixing dense and expert layers within the stack is not supported (only dense first layers)");
    }
    // Kimi spells most settings its own way: the first name found wins.
    let any = |keys: &[&str]| keys.iter().map(|k| &v[*k]).find(|x| !x.is_null()).unwrap_or(&Value::Null);
    let field = |k: &str| v[k].as_u64().map(|x| x as usize).ok_or_else(|| TritError::format(format!("missing '{k}'")));
    // DeepSeek/GLM: `n_shared_experts` expert-sized MLPs always on; sigmoid
    // scoring with the aux-loss-free correction bias.
    let shared = any(&["n_shared_experts", "num_shared_experts"]).as_u64().unwrap_or(0) as usize * field("moe_intermediate_size")?;
    // DeepSeek-V3 writes scoring_func explicitly; GLM-4.7/5 imply the same
    // aux-loss-free sigmoid routing through `topk_method = "noaux_tc"`, and
    // GLM-4.5 only by its architecture.
    let scoring = any(&["scoring_func", "moe_router_activation_func"]).as_str();
    let sigmoid = scoring == Some("sigmoid") || v["topk_method"].as_str() == Some("noaux_tc") || v["model_type"] == "glm4_moe";
    if sigmoid && v["moe_router_enable_expert_bias"].as_bool() == Some(false) {
        bail!(Config, "sigmoid routing without a correction bias is not supported");
    }
    // Kimi's router ranks by the corrected scores whatever its activation.
    if !sigmoid && v["moe_router_activation_func"].is_string() {
        bail!(Config, "Kimi softmax routing (with a correction bias) is not supported");
    }
    let top_k = any(&["num_experts_per_tok", "num_experts_per_token"]).as_u64().map(|x| x as usize);
    Ok(Some(MoeConfig {
        num_experts: num_experts as usize,
        experts_per_token: top_k.ok_or_else(|| TritError::format("missing 'num_experts_per_tok'"))?,
        expert_intermediate_size: field("moe_intermediate_size")?,
        normalize_weights: any(&["norm_topk_prob", "moe_renormalize"]).as_bool().unwrap_or(false),
        routing: if sigmoid { Routing::Sigmoid } else { Routing::Softmax },
        dense_layers: v["first_k_dense_replace"].as_u64().map_or(0, |x| x as usize),
        shared_intermediate_size: shared,
        routed_scaling_factor: v["routed_scaling_factor"].as_f64().map_or(1.0, |x| x as f32),
        n_group: any(&["n_group", "num_expert_group"]).as_u64().unwrap_or(0) as usize,
        topk_group: v["topk_group"].as_u64().unwrap_or(0) as usize,
        shared_gate: false,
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
                .ok_or_else(|| TritError::format("YaRN needs 'original_max_position_embeddings'"))?;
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

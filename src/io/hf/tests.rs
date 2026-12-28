use serde_json::Value;

use super::{config_from_hf, MAX_IMPORTED_CONTEXT};
use crate::models::{ActivationKind, LayerAttention, Routing};
use crate::nn::RopeScaling;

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
    assert!(config_from_hf(&bitnet, true).unwrap().sub_norms && !c.sub_norms);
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
            "attention_k_eq_v": true, "tie_word_embeddings": true, "hidden_size_per_layer_input": 0,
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

/// The text config of `google/gemma-4-E2B-it`: the last 20 of 35 layers
/// share keys and values (and have double-wide MLPs), per-layer inputs of
/// width 256, global layers without K=V or a KV head count of their own.
#[test]
fn gemma4_e2b_config_mapping() {
    let layer_types: Vec<&str> = (0..35).map(|i| if i % 5 == 4 { "full_attention" } else { "sliding_attention" }).collect();
    let mut v: serde_json::Value = serde_json::json!({
        "model_type": "gemma4_text", "hidden_size": 1536, "intermediate_size": 6144, "num_hidden_layers": 35,
        "num_attention_heads": 8, "num_key_value_heads": 1, "num_global_key_value_heads": null,
        "head_dim": 256, "global_head_dim": 512, "vocab_size": 262144, "max_position_embeddings": 131072,
        "hidden_activation": "gelu_pytorch_tanh", "final_logit_softcapping": 30.0, "attention_k_eq_v": false,
        "hidden_size_per_layer_input": 256, "vocab_size_per_layer_input": 262144, "num_kv_shared_layers": 20,
        "use_double_wide_mlp": true, "use_bidirectional_attention": null, "tie_word_embeddings": true,
        "sliding_window": 512, "layer_types": layer_types,
        "rope_parameters": {
            "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}
        }
    });
    let c = config_from_hf(&v, false).unwrap();
    assert_eq!((c.kv_shared_layers, c.first_kv_shared_layer()), (20, 15));
    // Sliding layers reuse layer 13 (the last sliding one before 15), global layers layer 14.
    assert_eq!([15, 18, 19, 34].map(|i| c.kv_source(i)), [Some(13), Some(13), Some(14), Some(14)]);
    assert_eq!([c.layer_intermediate_size(14), c.layer_intermediate_size(15)], [6144, 12288]);
    assert_eq!(c.per_layer_inputs.map(|p| (p.width, p.vocab_size)), Some((256, 262144)));
    // Checkpoint shapes: k_proj [256, 1536] on sliding, [512, 1536] on global layers.
    assert_eq!((c.layer_kv_dim(13), c.layer_kv_dim(14)), (256, 512));
    // Only 15 layers cache keys and values: 12 sliding + 3 global, K and V, f16.
    assert_eq!(c.kv_cache_bytes(1, 1, crate::dtype::DType::F16, 0), 2 * (12 * 256 + 3 * 512) * 2);
    // E4B leaves out the double-wide MLPs; without the key transformers uses
    // per-layer inputs of width 256.
    v["use_double_wide_mlp"] = false.into();
    v.as_object_mut().unwrap().remove("hidden_size_per_layer_input");
    let c = config_from_hf(&v, false).unwrap();
    assert_eq!((c.layer_intermediate_size(15), c.per_layer_inputs.map(|p| p.width)), (6144, Some(256)));
    v["use_bidirectional_attention"] = "all".into();
    assert!(config_from_hf(&v, false).is_err());
    v["use_bidirectional_attention"] = serde_json::Value::Null;
    v["enable_moe_block"] = true.into();
    assert!(config_from_hf(&v, false).unwrap_err().to_string().contains("mixture-of-experts"));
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

#[test]
fn chat_templates_of_model_directories() {
    let dir = crate::testing::TempDir::new("hf-chat-template");
    assert_eq!(super::chat_template(dir.path()), None);
    let config =
        |template: Value| std::fs::write(dir.file("tokenizer_config.json"), serde_json::json!({ "chat_template": template }).to_string());
    config(Value::from("plain")).unwrap();
    assert_eq!(super::chat_template(dir.path()).as_deref(), Some("plain"));
    config(serde_json::json!([{ "name": "tool_use", "template": "tools" }, { "name": "default", "template": "chat" }])).unwrap();
    assert_eq!(super::chat_template(dir.path()).as_deref(), Some("chat"));
    // Newer models keep it in a file of its own.
    std::fs::write(dir.file("chat_template.jinja"), "jinja").unwrap();
    assert_eq!(super::chat_template(dir.path()).as_deref(), Some("jinja"));
}

/// A partial MLA or DSA-indexer config names the missing key instead of
/// panicking on it.
#[test]
fn incomplete_mla_and_indexer_configs_name_the_missing_key() {
    let full: Value = serde_json::json!({
        "hidden_size": 64, "intermediate_size": 176, "num_hidden_layers": 2, "num_attention_heads": 4, "vocab_size": 100,
        "kv_lora_rank": 16, "q_lora_rank": 8, "qk_nope_head_dim": 8, "qk_rope_head_dim": 4, "v_head_dim": 8,
        "index_topk": 4, "index_n_heads": 2, "index_head_dim": 8
    });
    config_from_hf(&full, true).unwrap();
    for key in ["qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "index_n_heads", "index_head_dim"] {
        let mut v = full.clone();
        v.as_object_mut().unwrap().remove(key);
        let err = config_from_hf(&v, true).unwrap_err().to_string();
        assert!(err.contains(&format!("missing '{key}'")), "{key}: {err}");
    }
}

/// Falcon-E names Llama's architecture and only its weights are BitNet's;
/// `transformers`' BitNet has sub-norms and a squared ReLU of its own.
#[test]
fn activations_and_sub_norms_are_mapped_by_name() {
    let config = |extra: Value| {
        let mut v = serde_json::json!({"hidden_size": 64, "intermediate_size": 176, "num_hidden_layers": 2,
            "num_attention_heads": 4, "vocab_size": 100});
        v.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        config_from_hf(&v, true)
    };
    let of = |extra: Value| config(extra).map(|c| (c.activation, c.sub_norms, c.activation_blocks)).unwrap();
    let falcon =
        serde_json::json!({"architectures": ["LlamaForCausalLM"], "hidden_act": "silu", "quantization_config": {"quant_method": "bitnet"}});
    assert_eq!(of(falcon), (ActivationKind::Silu, false, false));
    let b1_58 = serde_json::json!({"architectures": ["BitNetForCausalLM"], "model_type": "bitnet", "hidden_act": "relu2"});
    assert_eq!(of(b1_58), (ActivationKind::Relu2, true, false));
    assert_eq!(of(serde_json::json!({"model_type": "bitnet"})), (ActivationKind::Relu2, true, false));
    // Gemma's `hidden_act` is not what its code reads.
    let gemma = serde_json::json!({"hidden_activation": "gelu_pytorch_tanh", "hidden_act": "gelu"});
    assert_eq!(of(gemma), (ActivationKind::Gelu, false, true));
    for name in ["gelu", "relu", "xielu"] {
        let e = config(serde_json::json!({"hidden_act": name})).unwrap_err().to_string();
        assert!(e.contains(&format!("activation '{name}' is not supported")), "{e}");
    }
}

/// GLM-4.5 configs name neither a scoring function nor a `topk_method`: its
/// code always scores experts by a sigmoid and the correction bias.
#[test]
fn glm_4_5_routes_by_sigmoid_scores() {
    let v = serde_json::json!({"architectures": ["Glm4MoeForCausalLM"], "model_type": "glm4_moe", "attention_bias": true,
        "hidden_size": 64, "intermediate_size": 176, "num_hidden_layers": 2, "num_attention_heads": 4, "vocab_size": 100,
        "hidden_act": "silu", "moe_intermediate_size": 32, "n_routed_experts": 8, "num_experts_per_tok": 2, "norm_topk_prob": true});
    assert_eq!(config_from_hf(&v, true).unwrap().moe.unwrap().routing, Routing::Sigmoid);
}

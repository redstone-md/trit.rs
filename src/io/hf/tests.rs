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

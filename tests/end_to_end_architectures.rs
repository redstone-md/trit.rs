//! Cross-module scenarios: model architectures beyond the dense Llama shape
//! (mixture of experts, Gemma-4- and GLM-shaped models).

mod common;

use common::models::{assert_same_logits, logits, lossless, tiny_config, PROBE};
use trit::io::{export_trit, load_model, LoadOptions};
use trit::nn::Module;
use trit::prelude::*;
use trit::testing::TempDir;

/// Packed mixture-of-experts models (grouped expert kernels) reproduce the
/// latent model they were exported from.
#[test]
fn moe_export_matches_latent_model() {
    let dir = TempDir::new("moe");
    manual_seed(21);
    let mut cfg = tiny_config(30);
    cfg.moe = Some(trit::models::MoeConfig {
        num_experts: 8,
        experts_per_token: 3,
        expert_intermediate_size: 24,
        normalize_weights: true,
        ..trit::models::MoeConfig::DEFAULTS
    });
    cfg.mlp_clamp = Some(0.1);
    let latent = Transformer::new(cfg).unwrap();
    let path = dir.file("moe.trit");
    export_trit(&path, &latent, None, &lossless()).unwrap();
    let packed = load_model(&path, &LoadOptions::default()).unwrap().model;
    assert_eq!(packed.named_buffers().len(), 2 * (4 + 8 * 3));
    assert_same_logits(&packed, &latent, 1e-3);
}

/// Tiny Gemma-4-shaped model: hybrid sliding/full attention with K=V global
/// layers, v-norm, sandwich norms, gelu, softcap — exercises every new seam.
#[test]
fn gemma4_shaped_tiny_forward() {
    manual_seed(7);
    let mut cfg = tiny_config(50);
    cfg.activation = trit::models::ActivationKind::Gelu;
    cfg.final_logit_softcap = Some(30.0);
    cfg.attention_scale = Some(1.0);
    cfg.embedding_scale = Some((cfg.hidden_size as f32).sqrt());
    cfg.sandwich_norms = true;
    cfg.v_norm = true;
    cfg.sliding_window = Some(7);
    cfg.num_layers = 2;
    cfg.layer_types = (0..cfg.num_layers)
        .map(|i| if i % 2 == 1 { trit::models::LayerAttention::Full } else { trit::models::LayerAttention::Sliding })
        .collect();
    cfg.layer_scalar = true;
    cfg.full_attention = Some(trit::models::AttentionOverride {
        num_kv_heads: 1,
        head_dim: cfg.head_dim,
        k_eq_v: true,
        rope_theta: Some(1e6),
        rotary_fraction: Some(0.5),
        rope_proportional: true,
    });
    cfg.validate().expect("valid");
    let model = Transformer::new(cfg).expect("build");
    let out = logits(&model, &PROBE).to_vec();
    assert!(out.iter().all(|x| x.is_finite()));
    let names: Vec<String> = model.named_parameters().iter().map(|(n, _)| n.clone()).collect();
    assert!(names.iter().any(|n| n == "layers.0.self_attn.v_proj.weight"), "{names:?}");
    assert!(!names.iter().any(|n| n == "layers.1.self_attn.v_proj.weight"), "{names:?}");
    assert!(names.iter().any(|n| n.contains("post_attention_layernorm")));
    assert!(names.iter().any(|n| n.contains("pre_feedforward_layernorm")));
    assert!(names.iter().any(|n| n.contains("post_feedforward_layernorm")));
    // v_norm is weight-less: no parameters for it.
    assert!(!names.iter().any(|n| n.contains("v_norm")));
    // Every layer carries its trained residual scalar.
    assert!(names.iter().any(|n| n == "layers.0.layer_scalar"), "{names:?}");
    assert!(names.iter().any(|n| n == "layers.1.layer_scalar"), "{names:?}");
}

/// DeepSeek/GLM-shaped MoE: sigmoid routing with correction bias, shared
/// expert, dense first layer.
#[test]
fn glm_shaped_moe_tiny_forward() {
    manual_seed(8);
    let mut cfg = tiny_config(50);
    cfg.num_layers = 2;
    cfg.moe = Some(trit::models::MoeConfig {
        num_experts: 4,
        experts_per_token: 2,
        expert_intermediate_size: 16,
        normalize_weights: true,
        routing: trit::models::Routing::Sigmoid,
        dense_layers: 1,
        shared_intermediate_size: 16,
        routed_scaling_factor: 2.5,
        n_group: 0,
        topk_group: 0,
        shared_gate: false,
    });
    cfg.validate().expect("valid");
    let model = Transformer::new(cfg).expect("build");
    let out = logits(&model, &PROBE).to_vec();
    assert!(out.iter().all(|x| x.is_finite()));
    let names: Vec<String> = model.named_parameters().iter().map(|(n, _)| n.clone()).collect();
    assert!(names.iter().any(|n| n == "layers.0.mlp.gate_proj.weight"), "dense first layer: {names:?}");
    assert!(names.iter().any(|n| n == "layers.1.mlp.gate.e_score_correction_bias"), "{names:?}");
    assert!(names.iter().any(|n| n == "layers.1.mlp.shared_experts.gate_proj.weight"), "{names:?}");
}

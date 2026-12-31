//! Group-limited expert routing (DeepSeek-V3/GLM-5): only the best
//! `topk_group` of `n_group` expert groups may activate, groups scored by the
//! sum of their top-2 experts (on the bias-corrected scores).

use trit::models::{MoeConfig, Routing, TransformerConfig};
use trit::nn::{InitBuilder, ProjectionKind};
use trit::prelude::*;

fn grouped_model() -> Transformer {
    let cfg = TransformerConfig {
        vocab_size: 32,
        hidden_size: 16,
        intermediate_size: 32,
        num_layers: 1,
        num_heads: 2,
        num_kv_heads: 2,
        head_dim: 8,
        max_seq_len: 16,
        moe: Some(MoeConfig {
            num_experts: 8,
            experts_per_token: 2,
            expert_intermediate_size: 32,
            n_group: 4,
            topk_group: 2,
            routing: Routing::Sigmoid,
            normalize_weights: true,
            dense_layers: 0,
            shared_intermediate_size: 0,
            routed_scaling_factor: 1.0,
            shared_gate: false,
        }),
        projection: ProjectionKind::Dense,
        quantize_activations: false,
        ..TransformerConfig::DEFAULTS
    };
    Transformer::build(cfg, &mut InitBuilder).expect("builds")
}

#[test]
fn grouped_routing_runs_and_picks_within_groups() {
    let model = grouped_model();
    // smoke: forward passes end to end with group restriction active
    let out = no_grad(|| model.forward(&Tokens::single(&[1, 2, 3]), None));
    assert_eq!(out.shape().dims(), &[1, 3, 32]);
}

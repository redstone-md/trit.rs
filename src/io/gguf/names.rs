//! llama.cpp's tensor names of trit parameters.

/// GGUF tensor for a trit parameter name, with fused expert tensors
/// resolved down to the rows of their expert.
pub(super) fn tensor_name(name: &str) -> Option<(String, Option<usize>)> {
    // `layers.N.mlp.experts.E.<part>_proj.weight` fuses into `blk.N.ffn_<part>_exps.weight`.
    if let Some((pre, post)) = name.split_once(".mlp.experts.") {
        let (expert, part) = post.split_once('.')?;
        let layer = pre.strip_prefix("layers.")?;
        let leaf = match part {
            "gate_proj.weight" => "ffn_gate_exps.weight",
            "up_proj.weight" => "ffn_up_exps.weight",
            "down_proj.weight" => "ffn_down_exps.weight",
            _ => return None,
        };
        return Some((format!("blk.{layer}.{leaf}"), expert.parse().ok()));
    }
    gguf_name(name).map(|n| (n, None))
}

/// GGUF tensor name for a trit parameter name.
fn gguf_name(name: &str) -> Option<String> {
    if name == "embed_tokens.weight" {
        return Some("token_embd.weight".into());
    }
    if name == "norm.weight" {
        return Some("output_norm.weight".into());
    }
    if name == "lm_head.weight" {
        return Some("output.weight".into());
    }
    let rest = name.strip_prefix("layers.")?;
    let (layer, rest) = rest.split_once('.')?;
    let leaf = match rest {
        "input_layernorm.weight" => "attn_norm.weight",
        "post_attention_layernorm.weight" => "ffn_norm.weight",
        "self_attn.q_proj.weight" => "attn_q.weight",
        "self_attn.k_proj.weight" => "attn_k.weight",
        "self_attn.v_proj.weight" => "attn_v.weight",
        "self_attn.o_proj.weight" => "attn_output.weight",
        "self_attn.q_proj.bias" => "attn_q.bias",
        "self_attn.k_proj.bias" => "attn_k.bias",
        "self_attn.v_proj.bias" => "attn_v.bias",
        "self_attn.q_norm.weight" => "attn_q_norm.weight",
        "self_attn.k_norm.weight" => "attn_k_norm.weight",
        "mlp.gate_proj.weight" => "ffn_gate.weight",
        "mlp.up_proj.weight" => "ffn_up.weight",
        "mlp.down_proj.weight" => "ffn_down.weight",
        // Multi-head latent attention (llama.cpp deepseek2/glm4moe naming).
        "self_attn.q_a_proj.weight" => "attn_q_a.weight",
        "self_attn.q_a_layernorm.weight" => "attn_q_a_norm.weight",
        "self_attn.q_b_proj.weight" => "attn_q_b.weight",
        "self_attn.kv_a_proj_with_mqa.weight" => "attn_kv_a_mqa.weight",
        "self_attn.kv_a_layernorm.weight" => "attn_kv_a_norm.weight",
        "self_attn.kv_b_proj.weight" => "attn_kv_b.weight",
        // DSA lightning indexer (deepseek32 / glm_dsa naming).
        "self_attn.indexer.wq_b.weight" => "indexer.attn_q_b.weight",
        "self_attn.indexer.wk.weight" => "indexer.attn_k.weight",
        "self_attn.indexer.weights_proj.weight" => "indexer.proj.weight",
        "self_attn.indexer.k_norm.weight" => "indexer.k_norm.weight",
        "self_attn.indexer.k_norm.bias" => "indexer.k_norm.bias",
        // Kimi Delta Attention (llama.cpp kimi-linear naming); `ssm_a`
        // holds -exp(A_log), inverted in `dense`.
        "self_attn.q_conv1d.weight" => "ssm_conv1d_q.weight",
        "self_attn.k_conv1d.weight" => "ssm_conv1d_k.weight",
        "self_attn.v_conv1d.weight" => "ssm_conv1d_v.weight",
        "self_attn.f_a_proj.weight" => "ssm_f_a.weight",
        "self_attn.f_b_proj.weight" => "ssm_f_b.weight",
        "self_attn.b_proj.weight" => "ssm_beta.weight",
        "self_attn.g_a_proj.weight" => "ssm_g_a.weight",
        "self_attn.g_b_proj.weight" => "ssm_g_b.weight",
        "self_attn.o_norm.weight" => "ssm_norm.weight",
        "self_attn.A_log" => "ssm_a",
        "self_attn.dt_bias" => "ssm_dt.bias",
        // Mixture-of-experts router, correction bias and shared expert.
        "mlp.gate.weight" => "ffn_gate_inp.weight",
        "mlp.gate.e_score_correction_bias" => "exp_probs_b.bias",
        "mlp.shared_experts.gate_proj.weight" => "ffn_gate_shexp.weight",
        "mlp.shared_experts.up_proj.weight" => "ffn_up_shexp.weight",
        "mlp.shared_experts.down_proj.weight" => "ffn_down_shexp.weight",
        _ => return None,
    };
    Some(format!("blk.{layer}.{leaf}"))
}

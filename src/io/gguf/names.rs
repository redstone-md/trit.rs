//! llama.cpp's tensor names of trit parameters.

/// BitNet b1.58 with SiLU, as llama.cpp computes files of this architecture.
pub(super) const BITNET: &str = "bitnet";
/// BitNet b1.58 with the squared ReLU of the 2B4T model (bitnet.cpp's files).
pub(super) const BITNET_B158: &str = "bitnet-b1.58";
/// Architecture of Qwen3.5: Gated DeltaNet layers between full attention.
pub(super) const QWEN35: &str = "qwen35";
/// Architectures of Kimi Linear and GLM-5.3-Flash: Kimi Delta Attention
/// layers between MLA layers without positional encoding.
pub(super) const KIMI_LINEAR: &str = "kimi-linear";
pub(super) const GLM5_NEXT: &str = "glm5-next";

/// Architecture of Qwen4 MoE: Qwen3.5's layers between gated residual
/// streams, sparse attention and hashed n-gram embeddings.
pub(super) const QWEN4: &str = "qwen4exp";

/// GGUF tensor for a trit parameter name, with fused expert tensors
/// resolved down to the rows of their expert, in files of architecture `arch`.
pub(super) fn tensor_name(arch: &str, name: &str) -> Option<(String, Option<usize>)> {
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
    gguf_name(arch, name).map(|n| (n, None))
}

/// [`tensor_name`] of the parameter `name` of the multi-token prediction head,
/// whose blocks follow the `layers` of the model.
pub(super) fn prediction_tensor_name(arch: &str, name: &str, layers: usize) -> Option<(String, Option<usize>)> {
    if let Some((block, rest)) = name.strip_prefix("layers.").and_then(|n| n.split_once('.')) {
        return tensor_name(arch, &format!("layers.{}.{rest}", layers + block.parse::<usize>().ok()?));
    }
    let leaf = match name {
        "fc.weight" => "eh_proj.weight",
        "pre_fc_norm_embedding.weight" => "enorm.weight",
        "pre_fc_norm_hidden.weight" => "hnorm.weight",
        _ => return Some((format!("blk.{layers}.nextn.hc_head_{}", name.strip_prefix("hc_out.")?), None)),
    };
    Some((format!("blk.{layers}.nextn.{leaf}"), None))
}

/// Matrices of a Qwen3.5 or Qwen4 linear-attention layer that llama.cpp's converter
/// stores as one, the rows of the first above those of the second.
const MERGED: [(&str, [&str; 2]); 2] =
    [("attn_qkv_gate.weight", ["attn_qkv.weight", "attn_gate.weight"]), ("ssm_beta_alpha.weight", ["ssm_beta.weight", "ssm_alpha.weight"])];

/// The merged tensor that can hold `gg`, and whether `gg` is its second part.
pub(super) fn merged_name(gg: &str) -> Option<(String, bool)> {
    MERGED.iter().find_map(|(merged, parts)| {
        let part = parts.iter().position(|p| gg.ends_with(&format!(".{p}")))?;
        Some((gg.replace(parts[part], merged), part == 1))
    })
}

/// The two tensors that can hold the MLA parameter `kv_b_proj` instead of one.
pub(super) fn split_kv_b(name: &str) -> Option<[String; 2]> {
    let layer = name.strip_prefix("layers.")?.strip_suffix(".self_attn.kv_b_proj.weight")?;
    Some(["attn_k_b", "attn_v_b"].map(|part| format!("blk.{layer}.{part}.weight")))
}

/// The block that the tensor `gg` belongs to.
pub(super) fn block(gg: &str) -> Option<usize> {
    gg.strip_prefix("blk.")?.split_once('.')?.0.parse().ok()
}

/// GGUF tensor name for a trit parameter name.
fn gguf_name(arch: &str, name: &str) -> Option<String> {
    if name == "embed_tokens.weight" {
        return Some("token_embd.weight".into());
    }
    if name == "norm.weight" {
        return Some("output_norm.weight".into());
    }
    if name == "lm_head.weight" {
        return Some("output.weight".into());
    }
    if let Some(part) = name.strip_prefix("hc_out.") {
        return Some(format!("output_hc_{part}"));
    }
    let rest = name.strip_prefix("layers.")?;
    let (layer, rest) = rest.split_once('.')?;
    let leaf = match rest {
        "input_layernorm.weight" => "attn_norm.weight",
        "post_attention_layernorm.weight" if arch == QWEN35 => "post_attention_norm.weight",
        "post_attention_layernorm.weight" => "ffn_norm.weight",
        "self_attn.q_proj.weight" => "attn_q.weight",
        "self_attn.k_proj.weight" => "attn_k.weight",
        "self_attn.v_proj.weight" => "attn_v.weight",
        "self_attn.o_proj.weight" => "attn_output.weight",
        "self_attn.q_proj.bias" => "attn_q.bias",
        "self_attn.k_proj.bias" => "attn_k.bias",
        "self_attn.v_proj.bias" => "attn_v.bias",
        // BitNet b1.58.
        "self_attn.attn_sub_norm.weight" => "attn_sub_norm.weight",
        "mlp.ffn_sub_norm.weight" => "ffn_sub_norm.weight",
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
        // Indexer, gated residual streams and n-gram embeddings (qwen4exp naming).
        "self_attn.indexer.q_proj.weight" => "indexer.q_proj.weight",
        "self_attn.indexer.k_proj.weight" => "indexer.k_proj.weight",
        "self_attn.indexer.q_norm.weight" => "indexer.q_norm.weight",
        "hc_attn.norm.weight" => "hc_attn_norm.weight",
        "hc_attn.down_inject.weight" => "hc_attn_down_inject.weight",
        "hc_attn.up.weight" => "hc_attn_up.weight",
        "hc_ffn.norm.weight" => "hc_ffn_norm.weight",
        "hc_ffn.down_inject.weight" => "hc_ffn_down_inject.weight",
        "hc_ffn.up.weight" => "hc_ffn_up.weight",
        "ngrams.table.weight" => return Some("per_layer_token_embd.weight".into()),
        "ngrams.key_proj.weight" => "ple_key.weight",
        "ngrams.value_proj.weight" => "ple_value.weight",
        "ngrams.norm_key.weight" => "ple_norm_key.weight",
        "ngrams.norm_query.weight" => "ple_norm_query.weight",
        "ngrams.norm_conv.weight" => "ple_norm_conv.weight",
        "ngrams.conv1d.weight" => "ple_conv1d.weight",
        // The token groups of DSA's indexer, and hyper-connections (glm5-next naming).
        "self_attn.indexer.index_kpool_compress_gate" => "indexer_compressor_gate.weight",
        "self_attn.indexer.index_kpool_compress_ape" => "indexer_compressor_ape.weight",
        "hc_attn_fn" => "hc_attn_fn.weight",
        "hc_attn_base" => "hc_attn_base.weight",
        "hc_attn_scale" => "hc_attn_scale.weight",
        "hc_ffn_fn" => "hc_ffn_fn.weight",
        "hc_ffn_base" => "hc_ffn_base.weight",
        "hc_ffn_scale" => "hc_ffn_scale.weight",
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
        // Gated DeltaNet (qwen35 naming); `ssm_a` as in KDA.
        "linear_attn.in_proj_qkv.weight" => "attn_qkv.weight",
        "linear_attn.in_proj_z.weight" => "attn_gate.weight",
        "linear_attn.in_proj_a.weight" => "ssm_alpha.weight",
        "linear_attn.in_proj_b.weight" => "ssm_beta.weight",
        "linear_attn.conv1d.weight" => "ssm_conv1d.weight",
        "linear_attn.norm.weight" => "ssm_norm.weight",
        "linear_attn.out_proj.weight" => "ssm_out.weight",
        "linear_attn.A_log" => "ssm_a",
        "linear_attn.dt_bias" => "ssm_dt.bias",
        // Mixture-of-experts router, correction bias and shared expert.
        "mlp.gate.weight" => "ffn_gate_inp.weight",
        "mlp.gate.e_score_correction_bias" => "exp_probs_b.bias",
        "mlp.shared_expert_gate.weight" => "ffn_gate_inp_shexp.weight",
        "mlp.shared_experts.gate_proj.weight" => "ffn_gate_shexp.weight",
        "mlp.shared_experts.up_proj.weight" => "ffn_up_shexp.weight",
        "mlp.shared_experts.down_proj.weight" => "ffn_down_shexp.weight",
        _ => return None,
    };
    Some(format!("blk.{layer}.{leaf}"))
}

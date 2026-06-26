//! Backward pass for ternary transformer model.
//!
//! Computes gradients using Straight-Through Estimator (STE).
//! Heavy loops are parallelized with rayon where safe (no overlapping writes).

use crate::model::ModelConfig;
use super::forward::ForwardState;
use super::helpers::*;
use rayon::prelude::*;

/// Gradients for all model parameters.
pub struct GradState {
    pub demb: Vec<f32>,
    pub dlm_head: Vec<f32>,
    pub layer_grads: Vec<Vec<f32>>,
    pub norm_grads: Vec<Vec<f32>>,
    pub dfinal_norm: Vec<f32>,
}

impl GradState {
    pub fn new(config: &ModelConfig) -> Self {
        let hidden = config.hidden_dim as usize;
        let n_heads = config.n_heads as usize;
        let n_kv_heads = config.n_kv_heads as usize;
        let head_dim = config.head_dim as usize;
        let vocab = config.vocab_size as usize;
        let n_layers = config.n_layers as usize;

        let attn_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let ffn_dim = ((hidden * 8 / 3 + 255) / 256) * 256;

        let mut layer_grads = Vec::with_capacity(7 * n_layers);
        let mut norm_grads = Vec::with_capacity(2 * n_layers);

        for _ in 0..n_layers {
            layer_grads.push(vec![0.0f32; hidden * hidden]);
            layer_grads.push(vec![0.0f32; hidden * kv_dim]);
            layer_grads.push(vec![0.0f32; hidden * kv_dim]);
            layer_grads.push(vec![0.0f32; attn_dim * hidden]);
            layer_grads.push(vec![0.0f32; hidden * ffn_dim]);
            layer_grads.push(vec![0.0f32; hidden * ffn_dim]);
            layer_grads.push(vec![0.0f32; ffn_dim * hidden]);
            norm_grads.push(vec![0.0f32; hidden]);
            norm_grads.push(vec![0.0f32; hidden]);
        }

        Self {
            demb: vec![0.0; vocab * hidden],
            dlm_head: vec![0.0; hidden * vocab],
            layer_grads,
            norm_grads,
            dfinal_norm: vec![0.0; hidden],
        }
    }
}

/// Precompute ternary weights (same logic as forward).
fn precompute_ternary(weight: &[f32], scale: f32) -> Vec<f32> {
    weight
        .iter()
        .map(|&w| {
            if w / scale > 0.5 { 1.0 }
            else if w / scale < -0.5 { -1.0 }
            else { 0.0 }
        })
        .collect()
}

fn compute_scale(weight: &[f32]) -> f32 {
    if weight.is_empty() { return 1.0; }
    let sum_abs: f32 = weight.iter().map(|w| w.abs()).sum();
    (sum_abs / weight.len() as f32).max(1e-7)
}

/// Compute backward pass.
pub fn backward(
    config: &ModelConfig,
    state: &ForwardState,
    latent_weights: &[Vec<f32>],
    norm_weights: &[Vec<f32>],
    targets: &[u32],
) -> GradState {
    let hidden = config.hidden_dim as usize;
    let n_heads = config.n_heads as usize;
    let n_kv_heads = config.n_kv_heads as usize;
    let head_dim = config.head_dim as usize;
    let vocab = config.vocab_size as usize;
    let n_layers = config.n_layers as usize;
    let seq_len = targets.len();

    let kv_dim = n_kv_heads * head_dim;
    let attn_dim = n_heads * head_dim;
    let ffn_dim = ((hidden * 8 / 3 + 255) / 256) * 256;
    let eps = 1e-5f32;

    let lm_head_idx = 7 * n_layers + 1;

    let mut grads = GradState::new(config);

    let mut dlogits = vec![0.0f32; seq_len * vocab];
    let mut dhidden = vec![0.0f32; seq_len * hidden];

    // ── 5. LM Head backward (parallel over positions) ───────────────
    for t in 0..seq_len {
        let target = targets[t] as usize;
        let logit_row = &state.logits[t * vocab..(t + 1) * vocab];
        let dl_row = &mut dlogits[t * vocab..(t + 1) * vocab];
        cross_entropy_backward(logit_row, target, dl_row);
    }

    {
        let scale = state.scales[lm_head_idx];
        let w = &latent_weights[lm_head_idx];

        // dlm_head: parallel over output rows
        grads.dlm_head
            .par_chunks_mut(vocab)
            .enumerate()
            .for_each(|(h, dh_row)| {
                for v in 0..vocab {
                    let mut acc = 0.0f32;
                    for t in 0..seq_len {
                        acc += dlogits[t * vocab + v] * state.final_norm[t * hidden + h];
                    }
                    dh_row[v] += acc;
                }
            });

        // dhidden: parallel over positions
        let ternary_lm = precompute_ternary(w, scale);
        dhidden
            .par_chunks_mut(hidden)
            .enumerate()
            .for_each(|(t, dh_row)| {
                let dl = &dlogits[t * vocab..(t + 1) * vocab];
                for h in 0..hidden {
                    let mut acc = 0.0f32;
                    for v in 0..vocab {
                        acc += dl[v] * ternary_lm[h * vocab + v];
                    }
                    dh_row[h] += acc * scale;
                }
            });
    }

    // ── 3. Final RMSNorm backward ───────────────────────────────────
    {
        let mut dhidden_new = vec![0.0f32; seq_len * hidden];
        let mut dfn_accum = vec![0.0f32; hidden];

        // Compute dx for each position in parallel, accumulate dweight serially (hidden is small)
        let results: Vec<Vec<f32>> = (0..seq_len)
            .into_par_iter()
            .map(|t| {
                let dout = &dhidden[t * hidden..(t + 1) * hidden];
                let norm_out = &state.final_norm[t * hidden..(t + 1) * hidden];
                rms_norm_backward_single(dout, norm_out, &norm_weights[2 * n_layers], eps, &mut vec![0.0; hidden])
            })
            .collect();

        // Accumulate dweight (serial, hidden is small ~384)
        for t in 0..seq_len {
            let dout = &dhidden[t * hidden..(t + 1) * hidden];
            let norm_out = &state.final_norm[t * hidden..(t + 1) * hidden];
            let mean_sq: f32 = norm_out.iter().map(|x| x * x).sum::<f32>() / hidden as f32;
            let rms = (mean_sq + eps).sqrt();
            let inv_rms = 1.0 / rms;
            for i in 0..hidden {
                dfn_accum[i] += dout[i] * norm_out[i] * inv_rms;
            }
        }
        grads.dfinal_norm = dfn_accum;

        for (t, dx) in results.into_iter().enumerate() {
            dhidden_new[t * hidden..(t + 1) * hidden].copy_from_slice(&dx);
        }
        dhidden = dhidden_new;
    }

    // ── 2. Transformer Layers backward (reverse order) ──────────────
    for layer in (0..n_layers).rev() {
        // ── b. Down projection backward ─────────────────────────────
        let mut dffn_mid = vec![0.0f32; seq_len * ffn_dim];
        ternary_linear_backward(
            &dhidden,
            &state.ffn_mid[layer],
            &latent_weights[7 * layer + 6],
            seq_len, ffn_dim, hidden,
            &mut grads.layer_grads[7 * layer + 6],
            &mut dffn_mid,
        );

        // ── c. SwiGLU backward (parallel over elements) ─────────────
        let mut dgate = vec![0.0f32; seq_len * ffn_dim];
        let mut dup = vec![0.0f32; seq_len * ffn_dim];

        dgate
            .par_iter_mut()
            .zip(dup.par_iter_mut())
            .zip(state.gate_proj[layer].par_iter())
            .zip(state.up_proj[layer].par_iter())
            .zip(dffn_mid.par_iter())
            .for_each(|((((dg, du), &gate), &up), &dmid)| {
                *dg = dmid * up * silu_grad(gate, 1.0);
                *du = dmid * silu(gate);
            });

        // ── d. Gate and Up projection backward ──────────────────────
        let mut dres2 = vec![0.0f32; seq_len * hidden];
        ternary_linear_backward(
            &dgate,
            &state.norm2[layer],
            &latent_weights[7 * layer + 4],
            seq_len, hidden, ffn_dim,
            &mut grads.layer_grads[7 * layer + 4],
            &mut dres2,
        );
        let mut dres2_up = vec![0.0f32; seq_len * hidden];
        ternary_linear_backward(
            &dup,
            &state.norm2[layer],
            &latent_weights[7 * layer + 5],
            seq_len, hidden, ffn_dim,
            &mut grads.layer_grads[7 * layer + 5],
            &mut dres2_up,
        );
        // Parallel accumulate
        dres2.par_iter_mut().zip(dres2_up.par_iter()).for_each(|(a, b)| *a += b);

        // ── e. RMSNorm before FFN backward ──────────────────────────
        let mut dres_attn = vec![0.0f32; seq_len * hidden];
        {
            let mut dw_accum = vec![0.0f32; hidden];
            let results: Vec<Vec<f32>> = (0..seq_len)
                .into_par_iter()
                .map(|t| {
                    rms_norm_backward_single(
                        &dres2[t * hidden..(t + 1) * hidden],
                        &state.norm2[layer][t * hidden..(t + 1) * hidden],
                        &norm_weights[2 * layer + 1],
                        eps,
                        &mut vec![0.0; hidden],
                    )
                })
                .collect();
            for t in 0..seq_len {
                let dout = &dres2[t * hidden..(t + 1) * hidden];
                let inp = &state.norm2[layer][t * hidden..(t + 1) * hidden];
                let mean_sq: f32 = inp.iter().map(|x| x * x).sum::<f32>() / hidden as f32;
                let rms = (mean_sq + eps).sqrt();
                let inv_rms = 1.0 / rms;
                for i in 0..hidden {
                    dw_accum[i] += dout[i] * inp[i] * inv_rms;
                }
            }
            grads.norm_grads[2 * layer + 1] = dw_accum;
            for (t, dx) in results.into_iter().enumerate() {
                dres_attn[t * hidden..(t + 1) * hidden].copy_from_slice(&dx);
            }
        }

        // ── g. O projection backward ────────────────────────────────
        let mut dattn_out = vec![0.0f32; seq_len * attn_dim];
        ternary_linear_backward(
            &dres_attn,
            &state.attn_out[layer],
            &latent_weights[7 * layer + 3],
            seq_len, attn_dim, hidden,
            &mut grads.layer_grads[7 * layer + 3],
            &mut dattn_out,
        );

        // ── h. Attention backward ───────────────────────────────────
        let mut dq = vec![0.0f32; seq_len * attn_dim];
        let mut dk = vec![0.0f32; seq_len * kv_dim];
        let mut dv = vec![0.0f32; seq_len * kv_dim];

        let scale_attn = 1.0 / (head_dim as f32).sqrt();

        for t in 0..seq_len {
            for head in 0..n_heads {
                let kv_head = head % n_kv_heads;

                // Recompute attention weights
                let q_offset = t * attn_dim + head * head_dim;
                let mut attn_scores = vec![0.0f32; t + 1];

                for t2 in 0..=t {
                    let k_offset = t2 * kv_dim + kv_head * head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += state.q_proj[layer][q_offset + d]
                            * state.k_proj[layer][k_offset + d];
                    }
                    attn_scores[t2] = dot * scale_attn;
                }

                let max_score = attn_scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_exp = 0.0f32;
                for s in attn_scores.iter_mut() {
                    *s = (*s - max_score).exp();
                    sum_exp += *s;
                }
                let inv_sum = 1.0 / sum_exp;
                for s in attn_scores.iter_mut() {
                    *s *= inv_sum;
                }

                // dV
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for t2 in 0..=t {
                        acc += attn_scores[t2]
                            * dattn_out[t2 * attn_dim + head * head_dim + d];
                    }
                    dv[t * kv_dim + kv_head * head_dim + d] += acc;
                }

                // dQ and dK
                for t2 in 0..=t {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += dattn_out[t * attn_dim + head * head_dim + d]
                            * state.v_proj[layer][t2 * kv_dim + kv_head * head_dim + d];
                    }
                    let d_score = dot * scale_attn;

                    for d in 0..head_dim {
                        dq[t * attn_dim + head * head_dim + d] +=
                            d_score * state.k_proj[layer][t2 * kv_dim + kv_head * head_dim + d];
                    }
                    for d in 0..head_dim {
                        dk[t2 * kv_dim + kv_head * head_dim + d] +=
                            d_score * state.q_proj[layer][t * attn_dim + head * head_dim + d];
                    }
                }
            }
        }

        // ── i. Q, K, V projection backward ──────────────────────────
        let mut dres1 = vec![0.0f32; seq_len * hidden];
        ternary_linear_backward(
            &dq, &state.norm1[layer], &latent_weights[7 * layer],
            seq_len, hidden, attn_dim,
            &mut grads.layer_grads[7 * layer], &mut dres1,
        );
        let mut dres1_k = vec![0.0f32; seq_len * hidden];
        ternary_linear_backward(
            &dk, &state.norm1[layer], &latent_weights[7 * layer + 1],
            seq_len, hidden, kv_dim,
            &mut grads.layer_grads[7 * layer + 1], &mut dres1_k,
        );
        let mut dres1_v = vec![0.0f32; seq_len * hidden];
        ternary_linear_backward(
            &dv, &state.norm1[layer], &latent_weights[7 * layer + 2],
            seq_len, hidden, kv_dim,
            &mut grads.layer_grads[7 * layer + 2], &mut dres1_v,
        );
        // Parallel accumulate
        dres1.par_iter_mut()
            .zip(dres1_k.par_iter())
            .zip(dres1_v.par_iter())
            .for_each(|((a, &b), &c)| *a += b + c);

        // ── j. RMSNorm before attention backward ────────────────────
        let mut dinput_layer = vec![0.0f32; seq_len * hidden];
        {
            let mut dw_accum = vec![0.0f32; hidden];
            let results: Vec<Vec<f32>> = (0..seq_len)
                .into_par_iter()
                .map(|t| {
                    rms_norm_backward_single(
                        &dres1[t * hidden..(t + 1) * hidden],
                        &state.norm1[layer][t * hidden..(t + 1) * hidden],
                        &norm_weights[2 * layer],
                        eps,
                        &mut vec![0.0; hidden],
                    )
                })
                .collect();
            for t in 0..seq_len {
                let dout = &dres1[t * hidden..(t + 1) * hidden];
                let inp = &state.norm1[layer][t * hidden..(t + 1) * hidden];
                let mean_sq: f32 = inp.iter().map(|x| x * x).sum::<f32>() / hidden as f32;
                let rms = (mean_sq + eps).sqrt();
                let inv_rms = 1.0 / rms;
                for i in 0..hidden {
                    dw_accum[i] += dout[i] * inp[i] * inv_rms;
                }
            }
            grads.norm_grads[2 * layer] = dw_accum;
            for (t, dx) in results.into_iter().enumerate() {
                dinput_layer[t * hidden..(t + 1) * hidden].copy_from_slice(&dx);
            }
        }

        dhidden = dinput_layer;
    }

    // ── 1. Embedding backward ───────────────────────────────────────
    for t in 0..seq_len {
        let token = targets[t] as usize;
        for h in 0..hidden {
            grads.demb[token * hidden + h] += dhidden[t * hidden + h];
        }
    }

    grads
}

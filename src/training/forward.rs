//! Forward pass for ternary transformer model.
//!
//! Full forward pass: embedding → transformer layers → LM head → loss.
//! Saves all intermediate activations for backward pass.
//! All per-position operations are parallelized with rayon.

use crate::model::ModelConfig;
use super::helpers::*;
use rayon::prelude::*;

/// Saved activations for backward pass.
pub struct ForwardState {
    pub embedding: Vec<f32>,
    pub norm1: Vec<Vec<f32>>,
    pub q_proj: Vec<Vec<f32>>,
    pub k_proj: Vec<Vec<f32>>,
    pub v_proj: Vec<Vec<f32>>,
    pub attn_out: Vec<Vec<f32>>,
    pub o_proj: Vec<Vec<f32>>,
    pub norm2: Vec<Vec<f32>>,
    pub gate_proj: Vec<Vec<f32>>,
    pub up_proj: Vec<Vec<f32>>,
    pub ffn_mid: Vec<Vec<f32>>,
    pub down_proj: Vec<Vec<f32>>,
    pub final_norm: Vec<f32>,
    pub logits: Vec<f32>,
    pub loss: f32,
    pub scales: Vec<f32>,
}

impl ForwardState {
    pub fn new(config: &ModelConfig, seq_len: usize) -> Self {
        let hidden = config.hidden_dim as usize;
        let n_heads = config.n_heads as usize;
        let n_kv_heads = config.n_kv_heads as usize;
        let head_dim = config.head_dim as usize;
        let vocab = config.vocab_size as usize;
        let n_layers = config.n_layers as usize;

        let kv_dim = n_kv_heads * head_dim;
        let attn_dim = n_heads * head_dim;
        let ffn_dim = ((hidden * 8 / 3 + 255) / 256) * 256;

        let zero_vec = || vec![0.0f32; seq_len * hidden];

        Self {
            embedding: vec![0.0; seq_len * hidden],
            norm1: vec![zero_vec(); n_layers],
            q_proj: vec![vec![0.0; seq_len * attn_dim]; n_layers],
            k_proj: vec![vec![0.0; seq_len * kv_dim]; n_layers],
            v_proj: vec![vec![0.0; seq_len * kv_dim]; n_layers],
            attn_out: vec![vec![0.0; seq_len * attn_dim]; n_layers],
            o_proj: vec![zero_vec(); n_layers],
            norm2: vec![zero_vec(); n_layers],
            gate_proj: vec![vec![0.0; seq_len * ffn_dim]; n_layers],
            up_proj: vec![vec![0.0; seq_len * ffn_dim]; n_layers],
            ffn_mid: vec![vec![0.0; seq_len * ffn_dim]; n_layers],
            down_proj: vec![zero_vec(); n_layers],
            final_norm: vec![0.0; seq_len * hidden],
            logits: vec![0.0; seq_len * vocab],
            loss: 0.0,
            scales: vec![0.0; 7 * n_layers + 2],
        }
    }
}

/// Compute ternary scale from latent weights
#[inline]
pub fn compute_scale(weights: &[f32]) -> f32 {
    if weights.is_empty() {
        return 1.0;
    }
    let sum_abs: f32 = weights.iter().map(|w| w.abs()).sum();
    (sum_abs / weights.len() as f32).max(1e-7)
}

/// Precompute ternary weights from latent weights
#[inline]
pub fn precompute_ternary(weight: &[f32], scale: f32) -> Vec<f32> {
    weight
        .iter()
        .map(|&w| {
            if w / scale > 0.5 {
                1.0
            } else if w / scale < -0.5 {
                -1.0
            } else {
                0.0
            }
        })
        .collect()
}

/// Run full forward pass.
pub fn forward(
    config: &ModelConfig,
    latent_weights: &[Vec<f32>],
    norm_weights: &[Vec<f32>],
    input_ids: &[u32],
    targets: &[u32],
) -> ForwardState {
    let hidden = config.hidden_dim as usize;
    let n_heads = config.n_heads as usize;
    let n_kv_heads = config.n_kv_heads as usize;
    let head_dim = config.head_dim as usize;
    let vocab = config.vocab_size as usize;
    let n_layers = config.n_layers as usize;
    let seq_len = input_ids.len();

    let kv_dim = n_kv_heads * head_dim;
    let attn_dim = n_heads * head_dim;
    let ffn_dim = ((hidden * 8 / 3 + 255) / 256) * 256;
    let eps = 1e-5f32;

    let emb_idx = 7 * n_layers;
    let lm_head_idx = 7 * n_layers + 1;

    let mut state = ForwardState::new(config, seq_len);

    // Compute and precompute ternary weights for all layers
    let mut ternary_cache: Vec<Vec<f32>> = Vec::with_capacity(7 * n_layers + 2);
    let mut scales = Vec::with_capacity(7 * n_layers + 2);
    for i in 0..(7 * n_layers + 2) {
        let s = compute_scale(&latent_weights[i]);
        scales.push(s);
        ternary_cache.push(precompute_ternary(&latent_weights[i], s));
    }
    state.scales = scales;

    // ── 1. Token Embedding (parallel over positions) ────────────────
    let emb_weight = &ternary_cache[emb_idx];
    let emb_scale = state.scales[emb_idx];
    state.embedding
        .par_chunks_mut(hidden)
        .enumerate()
        .for_each(|(t, chunk)| {
            let token = input_ids[t] as usize;
            let src = &emb_weight[token * hidden..(token + 1) * hidden];
            for i in 0..hidden {
                chunk[i] = src[i] * emb_scale;
            }
        });

    // ── 2. Transformer Layers ───────────────────────────────────────
    let mut hidden_states = state.embedding.clone();

    for layer in 0..n_layers {
        // ── a. RMSNorm before attention (parallel over positions) ───
        rms_norm_forward_batch(
            &hidden_states,
            &norm_weights[2 * layer],
            &mut state.norm1[layer],
            hidden,
            eps,
        );

        // ── b. Q, K, V projections (parallel over positions) ────────
        ternary_linear_forward(
            &state.norm1[layer],
            &latent_weights[7 * layer],
            seq_len, hidden, attn_dim,
            &mut state.q_proj[layer],
        );
        ternary_linear_forward(
            &state.norm1[layer],
            &latent_weights[7 * layer + 1],
            seq_len, hidden, kv_dim,
            &mut state.k_proj[layer],
        );
        ternary_linear_forward(
            &state.norm1[layer],
            &latent_weights[7 * layer + 2],
            seq_len, hidden, kv_dim,
            &mut state.v_proj[layer],
        );

        // ── c. RoPE on Q and K (parallel over positions) ────────────
        state.q_proj[layer]
            .par_chunks_mut(attn_dim)
            .zip(state.k_proj[layer].par_chunks_mut(kv_dim))
            .enumerate()
            .for_each(|(t, (q_chunk, k_chunk))| {
                for head in 0..n_heads {
                    let q_start = head * head_dim;
                    let q = &mut q_chunk[q_start..q_start + head_dim];
                    let kv_head = head % n_kv_heads;
                    let k_start = kv_head * head_dim;
                    let k = &mut k_chunk[k_start..k_start + head_dim];
                    apply_rope_single_head(q, k, t, head_dim);
                }
            });

        // ── d. GQA Attention (parallel over positions) ──────────────
        let scale_attn = 1.0 / (head_dim as f32).sqrt();
        let q_ref = &state.q_proj[layer];
        let k_ref = &state.k_proj[layer];
        let v_ref = &state.v_proj[layer];

        state.attn_out[layer]
            .par_chunks_mut(attn_dim)
            .enumerate()
            .for_each(|(t, out_chunk)| {
                for head in 0..n_heads {
                    let kv_head = head % n_kv_heads;
                    let q_offset = t * attn_dim + head * head_dim;
                    let out_head = &mut out_chunk[head * head_dim..(head + 1) * head_dim];

                    // Compute attention scores against all previous positions
                    let mut attn_scores = vec![0.0f32; t + 1];
                    for t2 in 0..=t {
                        let k_offset = t2 * kv_dim + kv_head * head_dim;
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot += q_ref[q_offset + d] * k_ref[k_offset + d];
                        }
                        attn_scores[t2] = dot * scale_attn;
                    }

                    // Softmax (numerically stable)
                    let max_score = attn_scores
                        .iter()
                        .cloned()
                        .fold(f32::NEG_INFINITY, f32::max);
                    let mut sum_exp = 0.0f32;
                    for s in attn_scores.iter_mut() {
                        *s = (*s - max_score).exp();
                        sum_exp += *s;
                    }
                    let inv_sum = 1.0 / sum_exp;
                    for s in attn_scores.iter_mut() {
                        *s *= inv_sum;
                    }

                    // Weighted sum of V
                    out_head.fill(0.0);
                    for d in 0..head_dim {
                        let mut acc = 0.0f32;
                        for t2 in 0..=t {
                            let v_offset = t2 * kv_dim + kv_head * head_dim;
                            acc += attn_scores[t2] * v_ref[v_offset + d];
                        }
                        out_head[d] = acc;
                    }
                }
            });

        // ── e. O projection (parallel over positions) ───────────────
        ternary_linear_forward(
            &state.attn_out[layer],
            &latent_weights[7 * layer + 3],
            seq_len, attn_dim, hidden,
            &mut state.o_proj[layer],
        );

        // ── f. Residual (parallel over elements) ────────────────────
        hidden_states
            .par_iter_mut()
            .zip(state.o_proj[layer].par_iter())
            .for_each(|(h, o)| *h += *o);

        // ── g. RMSNorm before FFN (parallel over positions) ─────────
        rms_norm_forward_batch(
            &hidden_states,
            &norm_weights[2 * layer + 1],
            &mut state.norm2[layer],
            hidden,
            eps,
        );

        // ── h. Gate and Up projections (parallel over positions) ────
        ternary_linear_forward(
            &state.norm2[layer],
            &latent_weights[7 * layer + 4],
            seq_len, hidden, ffn_dim,
            &mut state.gate_proj[layer],
        );
        ternary_linear_forward(
            &state.norm2[layer],
            &latent_weights[7 * layer + 5],
            seq_len, hidden, ffn_dim,
            &mut state.up_proj[layer],
        );

        // ── i. SwiGLU: silu(gate) * up (parallel over elements) ─────
        state.ffn_mid[layer]
            .par_iter_mut()
            .zip(state.gate_proj[layer].par_iter())
            .zip(state.up_proj[layer].par_iter())
            .for_each(|((mid, &gate), &up)| {
                *mid = silu(gate) * up;
            });

        // ── j. Down projection (parallel over positions) ─────────────
        ternary_linear_forward(
            &state.ffn_mid[layer],
            &latent_weights[7 * layer + 6],
            seq_len, ffn_dim, hidden,
            &mut state.down_proj[layer],
        );

        // ── k. Residual (parallel over elements) ────────────────────
        hidden_states
            .par_iter_mut()
            .zip(state.down_proj[layer].par_iter())
            .for_each(|(h, d)| *h += *d);
    }

    // ── 3. Final RMSNorm (parallel over positions) ──────────────────
    rms_norm_forward_batch(
        &hidden_states,
        &norm_weights[2 * n_layers],
        &mut state.final_norm,
        hidden,
        eps,
    );

    // ── 4. LM Head → Logits (parallel over positions) ──────────────
    let scale_lm = state.scales[lm_head_idx];
    let lm_ternary = &ternary_cache[lm_head_idx];

    state.logits
        .par_chunks_mut(vocab)
        .enumerate()
        .for_each(|(t, logit_row)| {
            let inp = &state.final_norm[t * hidden..(t + 1) * hidden];
            for v in 0..vocab {
                let mut acc = 0.0f32;
                for h in 0..hidden {
                    acc += inp[h] * lm_ternary[h * vocab + v];
                }
                logit_row[v] = acc * scale_lm;
            }
        });

    // ── 5. Cross-Entropy Loss ───────────────────────────────────────
    let total_loss: f32 = (0..seq_len)
        .into_par_iter()
        .map(|t| {
            let target = targets[t] as usize;
            let logit_row = &state.logits[t * vocab..(t + 1) * vocab];
            cross_entropy_loss(logit_row, target)
        })
        .sum();
    state.loss = total_loss / seq_len as f32;

    state
}

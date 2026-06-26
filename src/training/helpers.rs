//! Helper functions for transformer forward/backward pass.
//!
//! RMSNorm, RoPE, SiLU, cross-entropy loss, and ternary GEMM utilities.
//! All heavy loops are rayon-parallelized over sequence positions.

use rayon::prelude::*;

/// RMSNorm forward pass (per sequence position).
///
/// output[i] = input[i] / rms * weight[i]
/// where rms = sqrt(mean(input^2) + eps)
#[inline]
pub fn rms_norm_forward(
    input: &[f32],
    weight: &[f32],
    output: &mut [f32],
    eps: f32,
) {
    let n = input.len();
    debug_assert_eq!(n, weight.len());
    debug_assert_eq!(n, output.len());

    let mean_sq: f32 = input.iter().map(|x| x * x).sum::<f32>() / n as f32;
    let rms = (mean_sq + eps).sqrt();
    let inv_rms = 1.0 / rms;

    for i in 0..n {
        output[i] = input[i] * inv_rms * weight[i];
    }
}

/// Batch RMSNorm forward over all sequence positions in parallel.
pub fn rms_norm_forward_batch(
    input: &[f32],     // [seq_len * hidden]
    weight: &[f32],    // [hidden]
    output: &mut [f32], // [seq_len * hidden]
    hidden: usize,
    eps: f32,
) {
    let seq_len = input.len() / hidden;
    output
        .par_chunks_mut(hidden)
        .enumerate()
        .for_each(|(t, out_chunk)| {
            let inp = &input[t * hidden..(t + 1) * hidden];
            rms_norm_forward(inp, weight, out_chunk, eps);
        });
}

/// RMSNorm backward pass (single position).
pub fn rms_norm_backward_single(
    dout: &[f32],      // [hidden]
    input: &[f32],     // [hidden]
    weight: &[f32],    // [hidden]
    eps: f32,
    dweight: &mut [f32], // accumulated
) -> Vec<f32> {
    let n = input.len();
    let mean_sq: f32 = input.iter().map(|x| x * x).sum::<f32>() / n as f32;
    let rms = (mean_sq + eps).sqrt();
    let inv_rms = 1.0 / rms;

    for i in 0..n {
        dweight[i] += dout[i] * input[i] * inv_rms;
    }

    let mut dx = vec![0.0f32; n];
    let mut dot = 0.0f32;
    for i in 0..n {
        dx[i] = dout[i] * weight[i] * inv_rms;
        dot += dout[i] * weight[i] * input[i] * inv_rms;
    }
    let mean_dot = dot / n as f32;
    for i in 0..n {
        dx[i] -= input[i] * mean_dot * inv_rms;
    }

    dx
}

/// Batch RMSNorm backward over all positions.
pub fn rms_norm_backward_batch(
    dout: &[f32],       // [seq_len * hidden]
    norm_output: &[f32], // [seq_len * hidden] — the output saved from forward
    weight: &[f32],     // [hidden]
    hidden: usize,
    eps: f32,
    dweight: &mut [f32], // [hidden] — accumulated
) -> Vec<f32> {
    let seq_len = dout.len() / hidden;
    let mut dinput = vec![0.0f32; seq_len * hidden];

    // dweight must be accumulated atomically across threads → use thread-local buffers
    let mut dweight_accum = vec![0.0f32; hidden];

    let results: Vec<Vec<f32>> = (0..seq_len)
        .into_par_iter()
        .map(|t| {
            let d = &dout[t * hidden..(t + 1) * hidden];
            let inp = &norm_output[t * hidden..(t + 1) * hidden];
            rms_norm_backward_single(d, inp, weight, eps, &mut vec![0.0; hidden])
        })
        .collect();

    // Accumulate dweight from all positions (can be parallelized with atomic, but hidden is small)
    for t in 0..seq_len {
        let d = &dout[t * hidden..(t + 1) * hidden];
        let inp = &norm_output[t * hidden..(t + 1) * hidden];
        let mean_sq: f32 = inp.iter().map(|x| x * x).sum::<f32>() / hidden as f32;
        let rms = (mean_sq + eps).sqrt();
        let inv_rms = 1.0 / rms;
        for i in 0..hidden {
            dweight_accum[i] += d[i] * inp[i] * inv_rms;
        }
    }

    // Copy results into dinput
    for t in 0..seq_len {
        dinput[t * hidden..(t + 1) * hidden].copy_from_slice(&results[t]);
    }

    // Accumulate into caller's dweight
    for i in 0..hidden {
        dweight[i] += dweight_accum[i];
    }

    dinput
}

/// RMSNorm backward pass (legacy, kept for compatibility).
pub fn rms_norm_backward(
    dout: &[f32],
    input: &[f32],
    weight: &[f32],
    eps: f32,
    dweight: &mut [f32],
    dinput: &mut [f32],
) {
    let n = input.len();

    let mean_sq: f32 = input.iter().map(|x| x * x).sum::<f32>() / n as f32;
    let rms = (mean_sq + eps).sqrt();
    let inv_rms = 1.0 / rms;

    for i in 0..n {
        dweight[i] += dout[i] * input[i] * inv_rms;
    }

    let mut dot: f32 = 0.0;
    for i in 0..n {
        dinput[i] = dout[i] * weight[i] * inv_rms;
        dot += dout[i] * weight[i] * input[i] * inv_rms;
    }
    let mean_dot = dot / n as f32;
    for i in 0..n {
        dinput[i] -= input[i] * mean_dot * inv_rms;
    }
}

/// SiLU activation: silu(x) = x * sigmoid(x) = x / (1 + exp(-x))
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// SiLU derivative: d/dx silu(x) = s * (1 + x * (1 - s)) where s = sigmoid(x)
#[inline]
pub fn silu_grad(x: f32, dy: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    dy * s * (1.0 + x * (1.0 - s))
}

/// Cross-entropy loss for a single position.
#[inline]
pub fn cross_entropy_loss(logits: &[f32], target: usize) -> f32 {
    let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = logits.iter().map(|l| (l - max_logit).exp()).sum();
    max_logit + sum_exp.ln() - logits[target]
}

/// Cross-entropy backward: dL/dlogits = softmax(logits) - one_hot(target)
pub fn cross_entropy_backward(logits: &[f32], target: usize, dlogits: &mut [f32]) {
    let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = logits.iter().map(|l| (l - max_logit).exp()).sum();
    let inv_sum = 1.0 / sum_exp;

    for (i, dl) in dlogits.iter_mut().enumerate() {
        let prob = (logits[i] - max_logit).exp() * inv_sum;
        *dl = prob;
        if i == target {
            *dl -= 1.0;
        }
    }
}

/// Apply RoPE to a single head's Q and K vectors.
#[inline]
pub fn apply_rope_single_head(
    q: &mut [f32],
    k: &mut [f32],
    pos: usize,
    head_dim: usize,
) {
    for i in (0..head_dim).step_by(2) {
        let theta = 1.0 / 10000.0f32.powf(i as f32 / head_dim as f32);
        let angle = pos as f32 * theta;
        let cos = angle.cos();
        let sin = angle.sin();

        let q0 = q[i];
        let q1 = q[i + 1];
        q[i] = q0 * cos - q1 * sin;
        q[i + 1] = q0 * sin + q1 * cos;

        let k0 = k[i];
        let k1 = k[i + 1];
        k[i] = k0 * cos - k1 * sin;
        k[i + 1] = k0 * sin + k1 * cos;
    }
}

/// Ternary linear layer forward pass (parallelized over sequence positions).
///
/// weight layout: [out_dim][in_dim] (row-major)
/// Each position t is independent → parallelized with rayon.
pub fn ternary_linear_forward(
    input: &[f32],       // [seq_len * in_dim]
    weight: &[f32],      // [out_dim * in_dim]
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
    output: &mut [f32],  // [seq_len * out_dim]
) {
    let sum_abs: f32 = weight.iter().map(|w| w.abs()).sum();
    let scale = if weight.is_empty() {
        1.0
    } else {
        (sum_abs / weight.len() as f32).max(1e-7)
    };

    // Precompute ternary weights to avoid redundant work per thread
    let mut ternary_weights = vec![0.0f32; weight.len()];
    for (i, &w) in weight.iter().enumerate() {
        ternary_weights[i] = if w / scale > 0.5 {
            1.0
        } else if w / scale < -0.5 {
            -1.0
        } else {
            0.0
        };
    }

    // Parallel over sequence positions
    output
        .par_chunks_mut(out_dim)
        .enumerate()
        .for_each(|(t, out)| {
            let inp = &input[t * in_dim..(t + 1) * in_dim];
            for j in 0..out_dim {
                let mut acc = 0.0f32;
                let w_row = &ternary_weights[j * in_dim..(j + 1) * in_dim];
                for h in 0..in_dim {
                    acc += inp[h] * w_row[h];
                }
                out[j] = acc * scale;
            }
        });
}

/// Ternary linear layer backward pass (parallelized).
///
/// dweight: parallelized over output rows (each row writes to non-overlapping memory)
/// dinp: parallelized over sequence positions
pub fn ternary_linear_backward(
    dout: &[f32],        // [seq_len * out_dim]
    input: &[f32],       // [seq_len * in_dim]
    weight: &[f32],      // [out_dim * in_dim]
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
    dweight: &mut [f32], // [out_dim * in_dim]
    dinp: &mut [f32],    // [seq_len * in_dim]
) {
    let sum_abs: f32 = weight.iter().map(|w| w.abs()).sum();
    let scale = if weight.is_empty() {
        1.0
    } else {
        (sum_abs / weight.len() as f32).max(1e-7)
    };

    // Precompute ternary weights
    let mut ternary_weights = vec![0.0f32; weight.len()];
    for (i, &w) in weight.iter().enumerate() {
        ternary_weights[i] = if w / scale > 0.5 {
            1.0
        } else if w / scale < -0.5 {
            -1.0
        } else {
            0.0
        };
    }

    // dweight[j][h] = sum_t(dout[t][j] * input[t][h]) * scale
    // Parallelize over j (each row writes to non-overlapping memory)
    dweight
        .par_chunks_mut(in_dim)
        .enumerate()
        .for_each(|(j, dw_row)| {
            for h in 0..in_dim {
                let mut acc = 0.0f32;
                for t in 0..seq_len {
                    acc += dout[t * out_dim + j] * input[t * in_dim + h];
                }
                dw_row[h] += acc * scale;
            }
        });

    // dinp[t][h] = sum_j(dout[t][j] * w_ternary[j][h]) * scale
    // Parallelize over t
    dinp
        .par_chunks_mut(in_dim)
        .enumerate()
        .for_each(|(t, dinp_row)| {
            let dout_row = &dout[t * out_dim..(t + 1) * out_dim];
            for h in 0..in_dim {
                let mut acc = 0.0f32;
                for j in 0..out_dim {
                    acc += dout_row[j] * ternary_weights[j * in_dim + h];
                }
                dinp_row[h] += acc * scale;
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rms_norm_forward() {
        let input = vec![1.0, 2.0, 3.0, 4.0];
        let weight = vec![1.0, 1.0, 1.0, 1.0];
        let mut output = vec![0.0; 4];
        rms_norm_forward(&input, &weight, &mut output, 1e-5);

        let expected_rms: f32 = ((1.0f32 + 4.0 + 9.0 + 16.0) / 4.0 + 1e-5).sqrt();
        for (i, o) in output.iter().enumerate() {
            assert!((o - input[i] / expected_rms).abs() < 1e-5);
        }
    }

    #[test]
    fn test_silu() {
        assert!((silu(0.0) - 0.0).abs() < 1e-6);
        assert!((silu(1.0) - 0.7310586).abs() < 1e-4);
        assert!((silu(-1.0) - (-0.2689414)).abs() < 1e-4);
    }

    #[test]
    fn test_cross_entropy_loss() {
        let logits = vec![1.0, 2.0, 3.0];
        let loss = cross_entropy_loss(&logits, 2);
        assert!((loss - 0.4076).abs() < 0.01);
    }
}

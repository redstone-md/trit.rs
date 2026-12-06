//! Fused differentiable operations (`torch.nn.functional` analogue).
//!
//! These are implemented as single autograd nodes instead of compositions of
//! primitive ops, which keeps memory use and graph size small for the hot
//! paths of a transformer.

use std::sync::Arc;

use rayon::prelude::*;

use crate::kernels::attention::{self, AttentionShape};
use crate::kernels::softmax::log_sum_exp;
use crate::kernels::vector::{add_assign, sum_rows_into};
use crate::kernels::{gemm, half, q8, ternary};
use crate::quant::{fake_quantize_absmean, fake_quantize_row_i8, ActQuant, HalfMatrix, PackedTernary, Q8Matrix};
use crate::rng;
use crate::tensor::{will_record, Backward, Ctx, PassThrough, Shape, Tensor};

fn rows_of(x: &Tensor) -> (usize, usize) {
    let width = x.shape().last();
    (x.numel() / width.max(1), width)
}

// ── linear ────────────────────────────────────────────────────────────────

struct LinearBackward {
    m: usize,
    k: usize,
    n: usize,
}

impl Backward for LinearBackward {
    fn name(&self) -> &'static str {
        "LinearBackward"
    }

    fn backward(&self, ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let (m, k, n) = (self.m, self.k, self.n);
        let x = ctx.input(0).data();
        let w = ctx.input(1).data();
        let dx = ctx.grad_for(0, || {
            let mut dx = vec![0.0; m * k];
            gemm::matmul_nn(grad, &w, &mut dx, m, n, k, false);
            dx
        });
        let dw = ctx.grad_for(1, || {
            let mut dw = vec![0.0; n * k];
            gemm::matmul_tn(grad, &x, &mut dw, n, m, k, false);
            dw
        });
        let mut grads = vec![dx, dw];
        if ctx.num_inputs() > 2 {
            grads.push(ctx.grad_for(2, || {
                let mut db = vec![0.0; n];
                sum_rows_into(grad, n, &mut db);
                db
            }));
        }
        grads
    }
}

/// `y = x · Wᵀ + b` with `x: [..., in]`, `W: [out, in]`, `b: [out]`.
pub fn linear(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Tensor {
    let (m, k) = rows_of(x);
    let (n, k2) = (weight.size(0), weight.size(1));
    assert_eq!(k, k2, "linear: input features {k} vs weight {}", weight.shape());
    let mut y = vec![0.0; m * n];
    gemm::matmul_nt(&x.data(), &weight.data(), &mut y, m, k, n, false);
    let mut inputs = vec![x.clone(), weight.clone()];
    if let Some(b) = bias {
        assert_eq!(b.numel(), n, "linear: bias size");
        let bd = b.data();
        y.chunks_mut(n).for_each(|row| add_assign(row, &bd));
        inputs.push(b.clone());
    }
    let mut dims = x.dims().to_vec();
    *dims.last_mut().expect("linear input must have rank >= 1") = n;
    Tensor::from_op(y, dims, LinearBackward { m, k, n }, inputs)
}

// ── frozen linear layers (packed ternary, 16-bit) ────────────────────────

/// A frozen `[out, in]` weight matrix with its own input-gradient kernel.
pub trait FrozenWeight: Send + Sync + 'static {
    /// Name of the backward node.
    const BACKWARD: &'static str;
    fn out_features(&self) -> usize;
    fn in_features(&self) -> usize;
    /// `dx += dy · W`.
    fn input_grad(&self, dy: &[f32], tokens: usize, dx: &mut [f32]);
}

impl FrozenWeight for PackedTernary {
    const BACKWARD: &'static str = "PackedLinearBackward";
    fn out_features(&self) -> usize {
        self.rows()
    }
    fn in_features(&self) -> usize {
        self.cols()
    }
    fn input_grad(&self, dy: &[f32], tokens: usize, dx: &mut [f32]) {
        ternary::matmul_transposed_f32(dy, tokens, self, dx);
    }
}

impl FrozenWeight for HalfMatrix {
    const BACKWARD: &'static str = "HalfLinearBackward";
    fn out_features(&self) -> usize {
        self.rows()
    }
    fn in_features(&self) -> usize {
        self.cols()
    }
    fn input_grad(&self, dy: &[f32], tokens: usize, dx: &mut [f32]) {
        half::matmul_transposed(dy, tokens, self, dx);
    }
}

impl FrozenWeight for Q8Matrix {
    const BACKWARD: &'static str = "Q8LinearBackward";
    fn out_features(&self) -> usize {
        self.rows()
    }
    fn in_features(&self) -> usize {
        self.cols()
    }
    fn input_grad(&self, dy: &[f32], tokens: usize, dx: &mut [f32]) {
        q8::matmul_transposed(dy, tokens, self, dx);
    }
}

struct FrozenLinearBackward<W> {
    weight: Arc<W>,
    tokens: usize,
}

impl<W: FrozenWeight> Backward for FrozenLinearBackward<W> {
    fn name(&self) -> &'static str {
        W::BACKWARD
    }

    fn backward(&self, _ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let mut dx = vec![0.0; self.tokens * self.weight.in_features()];
        self.weight.input_grad(grad, self.tokens, &mut dx);
        vec![Some(dx)]
    }
}

/// `x · Wᵀ` for a frozen weight, computed by `forward(x, tokens, y)`;
/// gradients flow to the input only.
fn frozen_linear<W: FrozenWeight>(x: &Tensor, weight: &Arc<W>, forward: impl FnOnce(&[f32], usize, &mut [f32])) -> Tensor {
    let (tokens, k) = rows_of(x);
    let (out, inp) = (weight.out_features(), weight.in_features());
    assert_eq!(k, inp, "frozen linear: input features {k} vs weight {out}x{inp}");
    let mut y = vec![0.0; tokens * out];
    forward(&x.data(), tokens, &mut y);
    frozen_output(x, weight, y)
}

/// Wrap `y = x · Wᵀ` (already computed) as a tensor with the frozen-linear gradient.
fn frozen_output<W: FrozenWeight>(x: &Tensor, weight: &Arc<W>, y: Vec<f32>) -> Tensor {
    let (tokens, _) = rows_of(x);
    let mut dims = x.dims().to_vec();
    *dims.last_mut().expect("rank >= 1") = weight.out_features();
    Tensor::from_op(y, dims, FrozenLinearBackward { weight: weight.clone(), tokens }, vec![x.clone()])
}

/// Linear map with frozen packed ternary weights. With `quantize_activations`
/// the int8 kernel is used (exactly matching [`activation_quant`] in training);
/// the input gradient is straight-through over the activation quantisation.
pub fn packed_linear(x: &Tensor, weight: &Arc<PackedTernary>, act: impl Into<ActQuant>) -> Tensor {
    let act = act.into();
    frozen_linear(x, weight, |xd, tokens, y| match act {
        ActQuant::None => ternary::matmul_f32(xd, tokens, weight, y),
        mode => {
            let q = ternary::QuantizedRows::quantize_with(xd, weight.cols(), mode);
            // Decode of one token is the GPU case: the matrix streams once per
            // token either way, and the device has an order of magnitude more
            // memory bandwidth. Everything else stays on the CPU kernels.
            #[cfg(feature = "gpu")]
            if tokens == 1 {
                if let Some(out) = crate::gpu::dispatch::matvec(&q, weight) {
                    y.copy_from_slice(&out);
                    return;
                }
            }
            ternary::matmul_i8(&q, weight, y)
        }
    })
}

/// Several int8 [`packed_linear`] maps of the same input: the activations are
/// quantised once and all matrices are evaluated in one kernel pass.
pub fn packed_linear_many(x: &Tensor, weights: &[&Arc<PackedTernary>], act: ActQuant) -> Vec<Tensor> {
    let (_, k) = rows_of(x);
    assert!(weights.iter().all(|w| w.cols() == k), "packed linear: input features {k} do not match every weight");
    assert!(act != ActQuant::None, "fused packed projections quantise their input");
    let q = ternary::QuantizedRows::quantize_with(&x.data(), k, act);
    let matrices: Vec<&PackedTernary> = weights.iter().map(|w| w.as_ref()).collect();
    ternary::matmul_i8_many(&q, &matrices).into_iter().zip(weights).map(|(y, w)| frozen_output(x, w, y)).collect()
}

/// Linear map with frozen 16-bit weights (`x · Wᵀ`).
pub fn half_linear(x: &Tensor, weight: &Arc<HalfMatrix>) -> Tensor {
    frozen_linear(x, weight, |xd, tokens, y| half::matmul(xd, tokens, weight, y))
}

/// Linear map with frozen 8-bit weights (`x · Wᵀ`).
pub fn q8_linear(x: &Tensor, weight: &Arc<Q8Matrix>) -> Tensor {
    frozen_linear(x, weight, |xd, tokens, y| q8::matmul(xd, tokens, weight, y))
}

/// Look up rows of a frozen 8-bit table (no gradient).
pub fn q8_embedding(weight: &Q8Matrix, ids: &[u32], dims: &[usize]) -> Tensor {
    let (vocab, h) = weight.shape();
    let (out, shape) = gather_rows(ids, dims, vocab, h, |id, row| weight.row_f32(id, row));
    Tensor::from_vec(out, shape)
}

/// Look up rows of a frozen 16-bit table (no gradient).
pub fn half_embedding(weight: &HalfMatrix, ids: &[u32], dims: &[usize]) -> Tensor {
    let (vocab, h) = weight.shape();
    let (out, shape) = gather_rows(ids, dims, vocab, h, |id, row| weight.row_f32(id, row));
    Tensor::from_vec(out, shape)
}

/// Look up rows of a frozen packed ternary table (no gradient).
pub fn packed_embedding(weight: &PackedTernary, ids: &[u32], dims: &[usize]) -> Tensor {
    let (vocab, h) = weight.shape();
    let mut levels = vec![0i8; h];
    let (out, shape) = gather_rows(ids, dims, vocab, h, |id, row| weight.dequantize_row(id, &mut levels, row));
    Tensor::from_vec(out, shape)
}

// ── quantisation (straight-through) ──────────────────────────────────────

/// BitNet b1.58 weight quantisation: `RoundClip(W / mean|W|, -1, 1) · mean|W|`
/// in the forward pass, identity gradient in the backward pass.
pub fn ternary_ste(weight: &Tensor) -> Tensor {
    let (q, _) = fake_quantize_absmean(&weight.data());
    Tensor::from_op(q, weight.shape().clone(), PassThrough("TernarySTE"), vec![weight.clone()])
}

/// Per-token absmax int8 activation quantisation with identity gradient.
pub fn activation_quant(x: &Tensor) -> Tensor {
    activation_quant_with(x, ActQuant::Token)
}

/// Straight-through int8 fake-quantisation with the scale groups of `mode`
/// (identity for [`ActQuant::None`]).
pub fn activation_quant_with(x: &Tensor, mode: ActQuant) -> Tensor {
    if mode == ActQuant::None {
        return x.clone();
    }
    let (_, w) = rows_of(x);
    let group = mode.group(w);
    let mut out = vec![0.0; x.numel()];
    out.par_chunks_mut(w)
        .zip(x.data().par_chunks(w))
        .for_each(|(o, row)| o.chunks_mut(group).zip(row.chunks(group)).for_each(|(o, part)| fake_quantize_row_i8(part, o)));
    Tensor::from_op(out, x.shape().clone(), PassThrough("ActivationQuantSTE"), vec![x.clone()])
}

// ── embedding ────────────────────────────────────────────────────────────

struct EmbeddingBackward {
    ids: Vec<u32>,
}

impl Backward for EmbeddingBackward {
    fn name(&self) -> &'static str {
        "EmbeddingBackward"
    }

    fn backward(&self, ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let w = ctx.input(0);
        let h = w.size(1);
        let mut dw = vec![0.0; w.numel()];
        for (&id, g) in self.ids.iter().zip(grad.chunks(h)) {
            add_assign(&mut dw[id as usize * h..(id as usize + 1) * h], g);
        }
        vec![Some(dw)]
    }
}

/// Look up rows of `weight: [V, H]`; the result has shape `[*dims, H]`.
pub fn embedding(weight: &Tensor, ids: &[u32], dims: &[usize]) -> Tensor {
    let (vocab, h) = (weight.size(0), weight.size(1));
    let (out, shape) = {
        let wd = weight.data();
        gather_rows(ids, dims, vocab, h, |id, row| row.copy_from_slice(&wd[id * h..(id + 1) * h]))
    };
    Tensor::from_op(out, shape, EmbeddingBackward { ids: ids.to_vec() }, vec![weight.clone()])
}

/// Rows `ids` of a `[vocab, h]` table filled by `fill(id, row)`, shaped `[*dims, h]`.
fn gather_rows(ids: &[u32], dims: &[usize], vocab: usize, h: usize, mut fill: impl FnMut(usize, &mut [f32])) -> (Vec<f32>, Vec<usize>) {
    assert_eq!(ids.len(), dims.iter().product::<usize>(), "embedding: ids do not match dims");
    let mut out = vec![0.0; ids.len() * h];
    for (row, &id) in out.chunks_mut(h).zip(ids) {
        assert!((id as usize) < vocab, "token id {id} out of range for vocabulary of {vocab}");
        fill(id as usize, row);
    }
    let mut shape = dims.to_vec();
    shape.push(h);
    (out, shape)
}

// ── RMSNorm ──────────────────────────────────────────────────────────────

struct RmsNormBackward {
    inv_rms: Vec<f32>,
}

impl Backward for RmsNormBackward {
    fn name(&self) -> &'static str {
        "RmsNormBackward"
    }

    fn backward(&self, ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let x = ctx.input(0).data();
        let w = ctx.input(1).data();
        let h = w.len();
        let dx = ctx.grad_for(0, || {
            let mut dx = vec![0.0; x.len()];
            dx.par_chunks_mut(h).enumerate().for_each(|(r, dxr)| {
                let (xr, gr, inv) = (&x[r * h..(r + 1) * h], &grad[r * h..(r + 1) * h], self.inv_rms[r]);
                let dot: f32 = (0..h).map(|i| gr[i] * w[i] * xr[i] * inv).sum::<f32>() / h as f32;
                for i in 0..h {
                    dxr[i] = inv * (gr[i] * w[i] - xr[i] * inv * dot);
                }
            });
            dx
        });
        let dw = ctx.grad_for(1, || {
            x.par_chunks(h)
                .zip(grad.par_chunks(h))
                .zip(self.inv_rms.par_iter())
                .fold(
                    || vec![0.0; h],
                    |mut acc, ((xr, gr), &inv)| {
                        for i in 0..h {
                            acc[i] += gr[i] * xr[i] * inv;
                        }
                        acc
                    },
                )
                .reduce(
                    || vec![0.0; h],
                    |mut a, b| {
                        add_assign(&mut a, &b);
                        a
                    },
                )
        });
        vec![dx, dw]
    }
}

/// `y = x / sqrt(mean(x²) + eps) · w` over the last dimension.
pub fn rms_norm(x: &Tensor, weight: &Tensor, eps: f32) -> Tensor {
    let (rows, h) = rows_of(x);
    assert_eq!(weight.numel(), h, "rms_norm: weight size");
    let mut out = vec![0.0; x.numel()];
    let mut inv_rms = vec![0.0; rows];
    {
        let (xd, wd) = (x.data(), weight.data());
        out.par_chunks_mut(h).zip(inv_rms.par_iter_mut()).zip(xd.par_chunks(h)).for_each(|((o, inv), xr)| {
            *inv = 1.0 / (xr.iter().map(|v| v * v).sum::<f32>() / h as f32 + eps).sqrt();
            for i in 0..h {
                o[i] = xr[i] * *inv * wd[i];
            }
        });
    }
    Tensor::from_op(out, x.shape().clone(), RmsNormBackward { inv_rms }, vec![x.clone(), weight.clone()])
}

// ── rotary position embedding ────────────────────────────────────────────

/// Precomputed `cos`/`sin` tables, `[max_positions, head_dim / 2]`.
pub struct RopeTables {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub half: usize,
    pub max_positions: usize,
}

impl RopeTables {
    pub fn new(head_dim: usize, max_positions: usize, theta: f32) -> Self {
        assert!(head_dim.is_multiple_of(2), "rotary embedding needs an even head dimension");
        let (freqs, gain) = super::RopeScaling::frequencies(None, head_dim, theta);
        Self::from_frequencies(&freqs, max_positions, gain)
    }

    /// Tables for explicit rotation frequencies (one per pair of dimensions),
    /// with `cos`/`sin` multiplied by `gain`.
    pub fn from_frequencies(freqs: &[f32], max_positions: usize, gain: f32) -> Self {
        let half = freqs.len();
        let mut cos = Vec::with_capacity(max_positions * half);
        let mut sin = Vec::with_capacity(max_positions * half);
        for pos in 0..max_positions {
            for &freq in freqs {
                let angle = pos as f32 * freq;
                cos.push(angle.cos() * gain);
                sin.push(angle.sin() * gain);
            }
        }
        Self { cos, sin, half, max_positions }
    }

    /// Rotate every `d`-wide head of a `[B, T, H, D]` buffer in place ("rotate
    /// half" convention, compatible with Llama-family checkpoints). Only the
    /// first `2 · half` dimensions rotate (partial rotary embeddings).
    pub fn rotate(&self, data: &mut [f32], seq: usize, heads: usize, d: usize, start: usize, inverse: bool) {
        assert!(2 * self.half <= d, "rotary table of {} dims for heads of {d}", 2 * self.half);
        assert!(start + seq <= self.max_positions, "position {} exceeds rotary table of {}", start + seq, self.max_positions);
        data.par_chunks_mut(heads * d).enumerate().for_each(|(r, row)| {
            let pos = start + r % seq;
            let (c, s) = (&self.cos[pos * self.half..(pos + 1) * self.half], &self.sin[pos * self.half..(pos + 1) * self.half]);
            for head in row.chunks_mut(d) {
                let (x1, x2) = head[..2 * self.half].split_at_mut(self.half);
                for i in 0..self.half {
                    let sn = if inverse { -s[i] } else { s[i] };
                    let (a, b) = (x1[i], x2[i]);
                    x1[i] = a * c[i] - b * sn;
                    x2[i] = b * c[i] + a * sn;
                }
            }
        });
    }

    /// [`Self::rotate`] with explicit `[t, h, w]` positions per token (rows
    /// `r` of the `[B, T, H, D]` buffer use `positions[r % T]`): frequency
    /// `i` turns by the position on axis `axes[i]` (temporal when `axes` is
    /// empty or shorter).
    pub fn rotate_grid(&self, data: &mut [f32], positions: &[[u32; 3]], heads: usize, d: usize, axes: &[u8]) {
        let seq = positions.len();
        assert!(2 * self.half <= d && seq > 0 && data.len().is_multiple_of(seq * heads * d), "rotary buffer does not match");
        let max = positions.iter().flatten().copied().max().unwrap_or(0) as usize;
        assert!(max < self.max_positions, "position {max} exceeds rotary table of {}", self.max_positions);
        data.par_chunks_mut(heads * d).enumerate().for_each(|(r, row)| {
            let pos = &positions[r % seq];
            let at = |i: usize| (pos[axes.get(i).copied().unwrap_or(0) as usize] as usize) * self.half + i;
            for head in row.chunks_mut(d) {
                let (x1, x2) = head[..2 * self.half].split_at_mut(self.half);
                for i in 0..self.half {
                    let (c, s) = (self.cos[at(i)], self.sin[at(i)]);
                    let (a, b) = (x1[i], x2[i]);
                    x1[i] = a * c - b * s;
                    x2[i] = b * c + a * s;
                }
            }
        });
    }
}

struct RopeBackward {
    tables: Arc<RopeTables>,
    seq: usize,
    heads: usize,
    head_dim: usize,
    start: usize,
}

impl Backward for RopeBackward {
    fn name(&self) -> &'static str {
        "RopeBackward"
    }

    fn backward(&self, _ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let mut g = grad.to_vec();
        self.tables.rotate(&mut g, self.seq, self.heads, self.head_dim, self.start, true);
        vec![Some(g)]
    }
}

/// Apply rotary embeddings to `x: [B, T, H, D]` for positions `start..start+T`.
pub fn rope(x: &Tensor, tables: &Arc<RopeTables>, start: usize) -> Tensor {
    assert_eq!(x.ndim(), 4, "rope expects [B, T, H, D]");
    let (seq, heads, head_dim) = (x.size(1), x.size(2), x.size(3));
    let mut out = x.to_vec();
    tables.rotate(&mut out, seq, heads, head_dim, start, false);
    let op = RopeBackward { tables: tables.clone(), seq, heads, head_dim, start };
    Tensor::from_op(out, x.shape().clone(), op, vec![x.clone()])
}

// ── attention ────────────────────────────────────────────────────────────

struct AttentionBackward {
    shape: AttentionShape,
    probs: Vec<f32>,
}

impl Backward for AttentionBackward {
    fn name(&self) -> &'static str {
        "ScaledDotProductAttentionBackward"
    }

    fn backward(&self, ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let (q, k, v) = (ctx.input(0).data(), ctx.input(1).data(), ctx.input(2).data());
        let (dq, dk, dv) = attention::backward(&self.shape, &q, &k, &v, &self.probs, grad);
        vec![Some(dq), Some(dk), Some(dv)]
    }
}

/// Grouped-query attention. `q: [B, Tq, Hq, D]`, `k, v: [B, Tk, Hkv, D]`.
pub fn scaled_dot_product_attention(q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> Tensor {
    windowed_attention(q, k, v, causal, None)
}

/// [`scaled_dot_product_attention`] where each query also sees at most the
/// `window` keys before it (sliding-window attention).
pub fn windowed_attention(q: &Tensor, k: &Tensor, v: &Tensor, causal: bool, window: Option<usize>) -> Tensor {
    windowed_attention_scaled(q, k, v, causal, window, None)
}

/// [`windowed_attention`] with a score scale override (`None`: `1/√head_dim`).
pub fn windowed_attention_scaled(q: &Tensor, k: &Tensor, v: &Tensor, causal: bool, window: Option<usize>, scale: Option<f32>) -> Tensor {
    assert!(q.ndim() == 4 && k.ndim() == 4 && v.ndim() == 4, "attention expects rank-4 tensors");
    assert_eq!(k.shape(), v.shape(), "keys and values must have the same shape");
    let (b, tq, hq, d) = (q.size(0), q.size(1), q.size(2), q.size(3));
    let (tk, hkv) = (k.size(1), k.size(2));
    let mut shape = AttentionShape::contiguous(b, tq, tk, hq, hkv, d, causal).with_window(window);
    if let Some(scale) = scale {
        shape.scale = scale;
    }
    let mut out = vec![0.0; q.numel()];
    // Attention weights are only kept when the result is part of a graph.
    let track = will_record([q, k, v]);
    let mut probs = if track { vec![0.0; shape.probs_numel()] } else { Vec::new() };
    attention::forward(&shape, &q.data(), &k.data()[..], &v.data()[..], &mut out, track.then_some(probs.as_mut_slice()));
    Tensor::from_op(out, q.shape().clone(), AttentionBackward { shape, probs }, vec![q.clone(), k.clone(), v.clone()])
}

// ── losses ───────────────────────────────────────────────────────────────

struct CrossEntropyBackward {
    targets: Vec<u32>,
    ignore_index: Option<u32>,
    count: usize,
}

impl Backward for CrossEntropyBackward {
    fn name(&self) -> &'static str {
        "CrossEntropyBackward"
    }

    fn backward(&self, ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let logits = ctx.input(0).data();
        let c = ctx.input(0).shape().last();
        let scale = grad[0] / self.count.max(1) as f32;
        let mut dx = crate::tensor::softmax_rows(&logits, c, false);
        dx.par_chunks_mut(c).zip(self.targets.par_iter()).for_each(|(row, &t)| {
            if Some(t) == self.ignore_index {
                row.fill(0.0);
            } else {
                row[t as usize] -= 1.0;
                row.iter_mut().for_each(|v| *v *= scale);
            }
        });
        vec![Some(dx)]
    }
}

/// Mean cross-entropy of `logits: [..., C]` against class indices.
pub fn cross_entropy(logits: &Tensor, targets: &[u32], ignore_index: Option<u32>) -> Tensor {
    let (rows, c) = rows_of(logits);
    assert_eq!(rows, targets.len(), "cross_entropy: {} rows vs {} targets", rows, targets.len());
    let (sum, count) = logits
        .data()
        .par_chunks(c)
        .zip(targets.par_iter())
        .filter(|(_, t)| Some(**t) != ignore_index)
        .map(|(row, &t)| {
            assert!((t as usize) < c, "target {t} out of range for {c} classes");
            ((log_sum_exp(row) - row[t as usize]) as f64, 1usize)
        })
        .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    let loss = if count == 0 { 0.0 } else { (sum / count as f64) as f32 };
    let op = CrossEntropyBackward { targets: targets.to_vec(), ignore_index, count };
    Tensor::from_op(vec![loss], (), op, vec![logits.clone()])
}

/// Mean squared error.
pub fn mse_loss(input: &Tensor, target: &Tensor) -> Tensor {
    input.sub(target).square().mean()
}

/// Binary cross-entropy on probabilities.
pub fn binary_cross_entropy(prob: &Tensor, target: &Tensor) -> Tensor {
    let p = prob.clamp(1e-7, 1.0 - 1e-7);
    let pos = target.mul(&p.log());
    let neg = (1.0 - target).mul(&(1.0 - &p).log());
    pos.add(&neg).mean().neg()
}

// ── dropout ──────────────────────────────────────────────────────────────

struct MaskBackward {
    mask: Vec<f32>,
}

impl Backward for MaskBackward {
    fn name(&self) -> &'static str {
        "DropoutBackward"
    }

    fn backward(&self, _ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        vec![Some(grad.iter().zip(&self.mask).map(|(g, m)| g * m).collect())]
    }
}

/// Inverted dropout (identity when `!training` or `p == 0`).
pub fn dropout(x: &Tensor, p: f32, training: bool) -> Tensor {
    if !training || p <= 0.0 {
        return x.clone();
    }
    assert!(p < 1.0, "dropout probability must be < 1");
    let keep = 1.0 / (1.0 - p);
    let mut mask = rng::uniform_vec(x.numel(), 0.0, 1.0);
    mask.iter_mut().for_each(|m| *m = if *m >= p { keep } else { 0.0 });
    let out = x.data().iter().zip(&mask).map(|(v, m)| v * m).collect();
    Tensor::from_op(out, x.shape().clone(), MaskBackward { mask }, vec![x.clone()])
}

/// Reshape helper used by attention layers: `[B, T, H·D] → [B, T, H, D]`.
pub fn split_heads(x: &Tensor, heads: usize) -> Tensor {
    let d = x.dims();
    let (b, t, hd) = (d[0], d[1], d[2]);
    x.reshape(Shape::from([b, t, heads, hd / heads]))
}

/// Inverse of [`split_heads`].
pub fn merge_heads(x: &Tensor) -> Tensor {
    let d = x.dims();
    x.reshape(Shape::from([d[0], d[1], d[2] * d[3]]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::gradcheck;
    use crate::testing::param as p;

    #[test]
    fn linear_grads() {
        let (x, w, b) = (p(&[2, 3, 4], 1), p(&[5, 4], 2), p(&[5], 3));
        gradcheck(|t| linear(&t[0], &t[1], Some(&t[2])).square().sum(), &[x, w, b], 1e-2, 2e-2).unwrap();
    }

    #[test]
    fn rms_norm_grads() {
        let (x, w) = (p(&[3, 6], 4), p(&[6], 5));
        gradcheck(|t| rms_norm(&t[0], &t[1], 1e-5).mul(&t[0]).sum(), &[x, w], 1e-2, 2e-2).unwrap();
    }

    #[test]
    fn rope_is_orthogonal_and_differentiable() {
        let tables = Arc::new(RopeTables::new(4, 16, 10000.0));
        let x = p(&[1, 3, 2, 4], 6);
        let y = rope(&x, &tables, 2);
        let n = |t: &Tensor| t.square().sum().item();
        assert!((n(&x) - n(&y)).abs() < 1e-4);
        let w = Tensor::randn([1, 3, 2, 4]);
        gradcheck(|t| rope(&t[0], &tables, 1).mul(&w).sum(), &[x], 1e-2, 1e-2).unwrap();
    }

    #[test]
    fn attention_grads_gqa_causal() {
        let (q, k, v) = (p(&[2, 3, 4, 2], 7), p(&[2, 3, 2, 2], 8), p(&[2, 3, 2, 2], 9));
        let w = Tensor::randn([2, 3, 4, 2]);
        gradcheck(|t| scaled_dot_product_attention(&t[0], &t[1], &t[2], true).mul(&w).sum(), &[q, k, v], 1e-2, 2e-2).unwrap();
    }

    #[test]
    fn attention_matches_composite_ops() {
        let (q, k, v) = (p(&[1, 4, 2, 3], 10), p(&[1, 4, 2, 3], 11), p(&[1, 4, 2, 3], 12));
        let fused = scaled_dot_product_attention(&q, &k, &v, false);
        let qt = q.permute(&[0, 2, 1, 3]);
        let kt = k.permute(&[0, 2, 3, 1]);
        let vt = v.permute(&[0, 2, 1, 3]);
        let scores = qt.matmul(&kt).mul_scalar(1.0 / 3f32.sqrt()).softmax(-1);
        let reference = scores.matmul(&vt).permute(&[0, 2, 1, 3]);
        assert!(fused.allclose(&reference, 1e-4, 1e-5));
    }

    #[test]
    fn cross_entropy_value_and_grads() {
        let logits = Tensor::from_vec(vec![1.0, 2.0, 3.0], [1, 3]);
        assert!((cross_entropy(&logits, &[2], None).item() - 0.4076).abs() < 1e-3);
        let x = p(&[4, 5], 13);
        gradcheck(|t| cross_entropy(&t[0], &[1, 0, 4, 2], Some(0)), &[x], 1e-2, 1e-2).unwrap();
    }

    #[test]
    fn embedding_grads() {
        let w = p(&[6, 3], 14);
        let m = Tensor::randn([2, 2, 3]);
        gradcheck(|t| embedding(&t[0], &[1, 5, 1, 0], &[2, 2]).mul(&m).sum(), &[w], 1e-2, 1e-2).unwrap();
    }

    #[test]
    fn ste_ops_pass_gradients_through() {
        let w = p(&[4, 4], 15);
        let q = ternary_ste(&w);
        let scale = crate::quant::absmean_scale(&w.data());
        assert!(q.data().iter().all(|v| (v.abs() - scale).abs() < 1e-6 || *v == 0.0));
        q.sum().backward();
        assert!(w.grad().unwrap().data().iter().all(|&g| g == 1.0));
        let x = p(&[2, 8], 16);
        activation_quant(&x).sum().backward();
        assert!(x.grad().unwrap().data().iter().all(|&g| g == 1.0));
    }

    #[test]
    fn packed_linear_matches_ste_linear() {
        let w = p(&[7, 10], 17);
        let x = p(&[3, 10], 18);
        let packed = Arc::new(PackedTernary::quantize(&w.data(), 7, 10, crate::quant::TernaryLayout::COMPUTE).unwrap());
        for aq in [false, true] {
            let xin = if aq { activation_quant(&x) } else { x.clone() };
            let want = linear(&xin, &ternary_ste(&w), None);
            let got = packed_linear(&x, &packed, aq);
            assert!(got.allclose(&want, 1e-4, 1e-4), "act quant {aq}");
        }
        let fused = packed_linear_many(&x, &[&packed, &packed], ActQuant::Token);
        assert!(fused.iter().all(|y| y.allclose(&packed_linear(&x, &packed, true), 0.0, 0.0)));
        x.zero_grad();
        packed_linear(&x, &packed, true).sum().backward();
        let dense = Tensor::from_vec(packed.to_f32(), [7, 10]);
        let want = Tensor::ones([3, 7]).matmul(&dense);
        assert!(x.grad().unwrap().allclose(&want, 1e-5, 1e-5));
    }

    #[test]
    fn dropout_respects_mode() {
        let x = Tensor::ones([1000]).requires_grad_();
        assert_eq!(dropout(&x, 0.5, false).to_vec(), x.to_vec());
        let y = dropout(&x, 0.5, true);
        let kept = y.data().iter().filter(|&&v| v > 0.0).count();
        assert!(kept > 400 && kept < 600);
    }
}

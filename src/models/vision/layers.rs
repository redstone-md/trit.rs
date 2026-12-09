//! Building blocks of the vision tower: dense layers, LayerNorm, MLPs,
//! 2-D rotary embeddings, attention and encoder blocks.

use super::names::*;
use super::{VisionActivation, VisionConfig};
use crate::kernels::pool;
use crate::kernels::softmax::softmax_inplace;
use crate::kernels::tiled::{self, Columns, PanelSource, Rows};
use crate::nn::names::{BIAS, WEIGHT};
use crate::nn::{join_path, Buffer, Init, Matrix, Module, Param, ParamBuilder};
use crate::tensor::Tensor;
use crate::{bail, Result};

/// Epsilon of every LayerNorm of the encoder.
const LAYER_NORM_EPS: f32 = 1e-6;
/// Queries per attention task.
const QUERY_BLOCK: usize = 32;

/// `y = x Wᵀ + b` on a frozen (or `f32`) weight matrix.
pub(super) struct DenseLayer {
    weight: Matrix,
    bias: Tensor,
    out: usize,
}

impl DenseLayer {
    pub(super) fn build(b: &mut dyn ParamBuilder, path: &str, inp: usize, out: usize) -> Result<Self> {
        let weight = b.matrix(&join_path(path, WEIGHT), [out, inp], Init::KaimingUniform { fan_in: inp })?;
        if matches!(weight, Matrix::Packed(_)) {
            bail!(Config, "'{path}': vision weights must be dense (f32, f16, bf16 or q8), not ternary");
        }
        Ok(Self { weight, bias: b.tensor(&join_path(path, BIAS), &[out], Init::Zeros)?, out })
    }

    /// `x: [rows, in]` → `[rows, out]`.
    pub(super) fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut y = vec![0.0; rows * self.out];
        match &self.weight {
            Matrix::Half(h) => tiled::matmul(x, rows, h.as_ref(), &mut y),
            Matrix::Q8(q) => tiled::matmul(x, rows, q.as_ref(), &mut y),
            Matrix::Tensor(t) => {
                let w = t.data();
                tiled::matmul(x, rows, &Rows::new(&w, t.size(0), t.size(1)), &mut y)
            }
            Matrix::Packed(_) => unreachable!("rejected when built"),
        }
        let bias = self.bias.data();
        par_rows(&mut y, self.out, |_, row| row.iter_mut().zip(bias.iter()).for_each(|(v, b)| *v += b));
        y
    }
}

impl Module for DenseLayer {
    fn own_params(&self) -> Vec<Param> {
        let weight = match &self.weight {
            Matrix::Tensor(t) => Some(Param::dense(WEIGHT, t)),
            _ => None,
        };
        weight.into_iter().chain([Param::dense(BIAS, &self.bias)]).collect()
    }

    fn own_buffers(&self) -> Vec<(String, Buffer)> {
        match &self.weight {
            Matrix::Half(h) => vec![(WEIGHT.into(), Buffer::Half(h.clone()))],
            Matrix::Q8(q) => vec![(WEIGHT.into(), Buffer::Q8(q.clone()))],
            Matrix::Packed(p) => vec![(WEIGHT.into(), Buffer::Packed(p.clone()))],
            Matrix::Tensor(_) => Vec::new(),
        }
    }
}

/// LayerNorm with weight and bias.
pub(super) struct LayerNorm {
    weight: Tensor,
    bias: Tensor,
}

impl LayerNorm {
    pub(super) fn build(b: &mut dyn ParamBuilder, path: &str, size: usize) -> Result<Self> {
        Ok(Self {
            weight: b.tensor(&join_path(path, WEIGHT), &[size], Init::Ones)?,
            bias: b.tensor(&join_path(path, BIAS), &[size], Init::Zeros)?,
        })
    }

    pub(super) fn forward(&self, x: &[f32]) -> Vec<f32> {
        let (w, b) = (self.weight.data(), self.bias.data());
        let mut y = x.to_vec();
        par_rows(&mut y, w.len(), |_, row| layer_norm_row(row, &w, &b, LAYER_NORM_EPS));
        y
    }
}

impl Module for LayerNorm {
    fn own_params(&self) -> Vec<Param> {
        vec![Param::dense(WEIGHT, &self.weight), Param::dense(BIAS, &self.bias)]
    }
}

/// LayerNorm of one row in place: `(x - mean) / sqrt(var + eps) · w + b`.
#[inline]
pub(in crate::models) fn layer_norm_row(row: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    let n = row.len() as f32;
    let mean = row.iter().sum::<f32>() / n;
    let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    for ((v, w), b) in row.iter_mut().zip(w).zip(b) {
        *v = (*v - mean) * inv * w + b;
    }
}

/// `f(row_index, row)` for every `width`-wide row of `x`, in parallel.
pub(super) fn par_rows(x: &mut [f32], width: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let per_task = (1usize << 14).div_ceil(width.max(1)).max(1);
    pool::for_each_chunk(x, per_task * width, |c, chunk| {
        for (i, row) in chunk.chunks_mut(width).enumerate() {
            f(c * per_task + i, row);
        }
    });
}

/// Two-layer MLP `fc2(act(fc1(x)))`.
pub(super) struct Mlp {
    fc1: DenseLayer,
    fc2: DenseLayer,
    act: VisionActivation,
}

impl Mlp {
    pub(super) fn build(
        b: &mut dyn ParamBuilder,
        path: &str,
        inp: usize,
        hidden: usize,
        out: usize,
        act: VisionActivation,
    ) -> Result<Self> {
        Ok(Self {
            fc1: DenseLayer::build(b, &join_path(path, FC1), inp, hidden)?,
            fc2: DenseLayer::build(b, &join_path(path, FC2), hidden, out)?,
            act,
        })
    }

    pub(super) fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut h = self.fc1.forward(x, rows);
        par_rows(&mut h, self.fc1.out, |_, row| row.iter_mut().for_each(|v| *v = self.act.apply(*v)));
        self.fc2.forward(&h, rows)
    }
}

impl Module for Mlp {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![(FC1.into(), &self.fc1 as &dyn Module), (FC2.into(), &self.fc2)]
    }
}

/// `cos`/`sin` of the 2-D rotary embedding, `[patches, head_dim / 2]`: the
/// first half of the frequencies rotate by the patch row, the second by its column.
pub(super) struct Rotary {
    cos: Vec<f32>,
    sin: Vec<f32>,
    half: usize,
}

impl Rotary {
    pub(super) fn new(positions: &[(usize, usize)], head_dim: usize, theta: f32) -> Self {
        let (half, quarter) = (head_dim / 2, head_dim / 4);
        // inv_freq = 1 / θ^(2i / (head_dim / 2)), i < head_dim / 4.
        let inv: Vec<f32> = (0..quarter).map(|i| 1.0 / theta.powf((2 * i) as f32 / half as f32)).collect();
        let (mut cos, mut sin) = (Vec::with_capacity(positions.len() * half), Vec::with_capacity(positions.len() * half));
        for &(row, col) in positions {
            for pos in [row, col] {
                for &f in &inv {
                    let angle = pos as f32 * f;
                    cos.push(angle.cos());
                    sin.push(angle.sin());
                }
            }
        }
        Self { cos, sin, half }
    }

    /// Rotate the `head_dim`-wide heads of patch `p` ("rotate half" over the whole head).
    fn apply(&self, p: usize, heads: &mut [f32]) {
        let (c, s) = (&self.cos[p * self.half..(p + 1) * self.half], &self.sin[p * self.half..(p + 1) * self.half]);
        for head in heads.chunks_mut(2 * self.half) {
            let (x1, x2) = head.split_at_mut(self.half);
            for i in 0..self.half {
                let (a, b) = (x1[i], x2[i]);
                x1[i] = a * c[i] - b * s[i];
                x2[i] = b * c[i] + a * s[i];
            }
        }
    }
}

/// Bidirectional multi-head self-attention over one image's patches.
pub(super) struct Attention {
    pub(super) qkv: DenseLayer,
    pub(super) proj: DenseLayer,
    pub(super) heads: usize,
    pub(super) head_dim: usize,
}

impl Attention {
    pub(super) fn forward(&self, x: &[f32], n: usize, rotary: &Rotary) -> Vec<f32> {
        let (h, d) = (self.heads, self.head_dim);
        let width = h * d;
        // Rows of `[q (all heads), k, v]`.
        let mut qkv = self.qkv.forward(x, n);
        par_rows(&mut qkv, 3 * width, |p, row| rotary.apply(p, &mut row[..2 * width]));
        let scale = 1.0 / (d as f32).sqrt();
        let mut out = vec![0.0; n * width];
        let qkv = &qkv;
        pool::for_each_chunk(&mut out, QUERY_BLOCK * width, |blk, out| {
            let (i0, rows) = (blk * QUERY_BLOCK, out.len() / width);
            let mut scores = vec![0.0f32; rows * n];
            for head in 0..h {
                let keys = Rows { data: qkv, rows: n, depth: d, stride: 3 * width, offset: width + head * d };
                let queries = &qkv[i0 * 3 * width + head * d..];
                tiled::gemm(queries, 3 * width, rows, &keys, 0..n, &mut scores, n);
                for row in scores.chunks_mut(n) {
                    row.iter_mut().for_each(|s| *s *= scale);
                    softmax_inplace(row);
                }
                let values = Columns { data: qkv, rows: d, depth: n, stride: 3 * width, offset: 2 * width + head * d };
                tiled::gemm(&scores, n, rows, &values as &dyn PanelSource, 0..d, &mut out[head * d..], width);
            }
        });
        self.proj.forward(&out, n)
    }
}

impl Module for Attention {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![(QKV.into(), &self.qkv as &dyn Module), (PROJ.into(), &self.proj)]
    }
}

/// Pre-norm encoder block.
pub(super) struct Block {
    norm1: LayerNorm,
    pub(super) attn: Attention,
    norm2: LayerNorm,
    pub(super) mlp: Mlp,
}

impl Block {
    pub(super) fn build(b: &mut dyn ParamBuilder, path: &str, c: &VisionConfig) -> Result<Self> {
        let (h, attn) = (c.hidden_size, join_path(path, ATTN));
        Ok(Self {
            norm1: LayerNorm::build(b, &join_path(path, NORM1), h)?,
            attn: Attention {
                qkv: DenseLayer::build(b, &join_path(&attn, QKV), h, 3 * h)?,
                proj: DenseLayer::build(b, &join_path(&attn, PROJ), h, h)?,
                heads: c.num_heads,
                head_dim: c.head_dim(),
            },
            norm2: LayerNorm::build(b, &join_path(path, NORM2), h)?,
            mlp: Mlp::build(b, &join_path(path, MLP), h, c.intermediate_size, h, c.hidden_act)?,
        })
    }

    pub(super) fn forward(&self, x: &mut [f32], n: usize, rotary: &Rotary) {
        let attn = self.attn.forward(&self.norm1.forward(x), n, rotary);
        x.iter_mut().zip(&attn).for_each(|(x, a)| *x += a);
        let mlp = self.mlp.forward(&self.norm2.forward(x), n);
        x.iter_mut().zip(&mlp).for_each(|(x, m)| *x += m);
    }
}

impl Module for Block {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![(NORM1.into(), &self.norm1 as &dyn Module), (ATTN.into(), &self.attn), (NORM2.into(), &self.norm2), (MLP.into(), &self.mlp)]
    }
}

/// LayerNorm, then every merge window's patches concatenated through an MLP.
pub(super) struct Merger {
    pub(super) norm: LayerNorm,
    pub(super) mlp: Mlp,
}

impl Module for Merger {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        let mut c = vec![(NORM.into(), &self.norm as &dyn Module)];
        c.extend(self.mlp.children());
        c
    }
}

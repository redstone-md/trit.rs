//! Vision encoder of Qwen3-VL / Qwen3.5 vision-language models (as in
//! `transformers`' `Qwen3_5VisionModel`).
//!
//! An image arrives as [`ImagePatches`]: `temporal × patch × patch` pixel
//! cubes per channel, ordered by 2×2 merge windows. The encoder embeds every
//! patch (a `Conv3d` whose stride equals its kernel, i.e. one matrix
//! product), adds learned position embeddings resampled bilinearly to the
//! image's grid, runs pre-norm transformer blocks (LayerNorm with bias,
//! fused `qkv` with bias, full attention over the image's patches with 2-D
//! rotary embeddings, GELU-tanh MLP) and finally merges each 2×2 window into
//! one token of the language model's width (LayerNorm → MLP with exact GELU).
//!
//! All arithmetic is `f32` on frozen 16-bit or 8-bit weights; matrix
//! products and attention go through the cache-blocked [`tiled`] kernels,
//! attention one block of queries at a time, so memory stays proportional
//! to the number of patches.

use serde::{Deserialize, Serialize};

use crate::image::{patch_positions, ImagePatches, ImageProcessor, ImageProcessorConfig};
use crate::kernels::pool;
use crate::kernels::softmax::softmax_inplace;
use crate::kernels::tiled::{self, Columns, PanelSource, Rows};
use crate::nn::names::{BIAS, WEIGHT};
use crate::nn::{join_path, Buffer, Init, Matrix, Module, ModuleList, Param, ParamBuilder};
use crate::tensor::Tensor;
use crate::{bail, Result};

fn default_vision_theta() -> f32 {
    10_000.0
}

/// Epsilon of every LayerNorm of the encoder.
const LAYER_NORM_EPS: f32 = 1e-6;
/// Queries per attention task.
const QUERY_BLOCK: usize = 32;

/// Activation of the encoder blocks' MLPs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionActivation {
    /// `gelu_pytorch_tanh`.
    #[default]
    GeluTanh,
    /// Exact (erf) GELU, `gelu`.
    Gelu,
}

impl VisionActivation {
    /// The activation named `name` in a HuggingFace config.
    pub fn from_hf(name: &str) -> Option<Self> {
        match name {
            "gelu_pytorch_tanh" | "gelu_new" | "gelu_fast" => Some(Self::GeluTanh),
            "gelu" => Some(Self::Gelu),
            _ => None,
        }
    }

    fn apply(self, x: f32) -> f32 {
        match self {
            // 0.5 · (1 + tanh(u)) = sigmoid(2u): one exponential instead of a tanh.
            Self::GeluTanh => x / (1.0 + (-2.0 * 0.797_884_6 * (x + 0.044_715 * x * x * x)).exp()),
            Self::Gelu => gelu_erf(x),
        }
    }
}

/// Exact GELU `x · Φ(x)`.
fn gelu_erf(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// Error function: its Maclaurin series (in `f64`) where it converges
/// quickly, Abramowitz & Stegun 7.1.26 (error < 1.5e-7) in the tails.
fn erf(x: f32) -> f32 {
    let x = x as f64;
    if x.abs() < 3.0 {
        return erf_series(x) as f32;
    }
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let poly = t * (0.254_829_592 + t * (-0.284_496_736 + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    ((1.0 - poly * (-x * x).exp()).copysign(x)) as f32
}

/// Maclaurin series of `erf`, accurate to double precision for `|x| < 3`.
fn erf_series(x: f64) -> f64 {
    let (mut term, mut sum, x2) = (x, x, x * x);
    for n in 1..80 {
        term *= -x2 / n as f64;
        let add = term / (2 * n + 1) as f64;
        sum += add;
        if add.abs() < 1e-17 {
            break;
        }
    }
    sum * std::f64::consts::FRAC_2_SQRT_PI
}

/// Hyper-parameters of the vision tower, the image token ids of the
/// language model and the image preprocessing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    /// Width of the merged tokens (the language model's hidden size).
    pub out_hidden_size: usize,
    /// Learned position embeddings: a square grid of this many entries.
    pub num_position_embeddings: usize,
    #[serde(default)]
    pub hidden_act: VisionActivation,
    /// Base of the 2-D rotary embedding.
    #[serde(default = "default_vision_theta")]
    pub rope_theta: f32,
    /// `<|image_pad|>`: one per merged token.
    pub image_token_id: u32,
    /// `<|vision_start|>` and `<|vision_end|>` around the pad tokens.
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    /// Resizing and normalisation (`preprocessor_config.json`).
    #[serde(default)]
    pub preprocessing: ImageProcessorConfig,
}

impl VisionConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads.max(1)
    }

    /// Values of one flattened patch: channels × temporal × patch × patch.
    pub fn patch_dim(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    /// Patches merged into one language-model token.
    pub fn merge_unit(&self) -> usize {
        self.spatial_merge_size * self.spatial_merge_size
    }

    pub fn validate(&self) -> Result<()> {
        let side = (self.num_position_embeddings as f64).sqrt() as usize;
        if self.depth == 0 || self.num_heads == 0 || !self.hidden_size.is_multiple_of(self.num_heads) {
            bail!(Config, "vision tower: hidden size {} must be a positive multiple of {} heads", self.hidden_size, self.num_heads);
        }
        if !self.head_dim().is_multiple_of(4) {
            bail!(Config, "vision tower: head dim {} must be a multiple of 4 for 2-D rotary embeddings", self.head_dim());
        }
        if self.patch_size == 0 || self.temporal_patch_size == 0 || self.spatial_merge_size == 0 || self.in_channels != 3 {
            bail!(Config, "vision tower: invalid patch geometry (RGB input, positive patch and merge sizes needed)");
        }
        if side * side != self.num_position_embeddings || side == 0 {
            bail!(Config, "vision tower: {} position embeddings do not form a square grid", self.num_position_embeddings);
        }
        Ok(())
    }

    /// The image preprocessing of this tower; `max_pixels` additionally caps
    /// the resized area (fewer tokens, faster prefill).
    pub fn processor(&self, max_pixels: Option<usize>) -> ImageProcessor {
        let p = &self.preprocessing;
        let factor = self.patch_size * self.spatial_merge_size;
        // The cap never goes below one merged token or the tower's own minimum.
        let max = max_pixels.map_or(p.max_pixels, |m| m.min(p.max_pixels).max(p.min_pixels.min(p.max_pixels)).max(factor * factor));
        ImageProcessor {
            patch_size: self.patch_size,
            temporal_patch_size: self.temporal_patch_size,
            merge_size: self.spatial_merge_size,
            min_pixels: p.min_pixels.min(max),
            max_pixels: max,
            mean: p.image_mean,
            std: p.image_std,
        }
    }

    /// Parameters of the tower.
    pub fn num_params(&self) -> usize {
        let (h, f, m) = (self.hidden_size, self.intermediate_size, self.hidden_size * self.merge_unit());
        let block = 4 * h + (3 * h * h + 3 * h) + (h * h + h) + (h * f + f) + (f * h + h);
        self.patch_dim() * h
            + h
            + self.num_position_embeddings * h
            + self.depth * block
            + 2 * h
            + m * m
            + m
            + m * self.out_hidden_size
            + self.out_hidden_size
    }
}

/// Attribute names of the tower (as in `transformers`).
pub mod names {
    pub const VISUAL: &str = "visual";
    pub const PATCH_EMBED_PROJ: &str = "patch_embed.proj";
    pub const POS_EMBED: &str = "pos_embed";
    pub const BLOCKS: &str = "blocks";
    pub const NORM1: &str = "norm1";
    pub const NORM2: &str = "norm2";
    pub const ATTN: &str = "attn";
    pub const QKV: &str = "qkv";
    pub const PROJ: &str = "proj";
    pub const MLP: &str = "mlp";
    pub const FC1: &str = "linear_fc1";
    pub const FC2: &str = "linear_fc2";
    pub const MERGER: &str = "merger";
    pub const NORM: &str = "norm";
}

use names::*;

/// `y = x Wᵀ + b` on a frozen (or `f32`) weight matrix.
struct DenseLayer {
    weight: Matrix,
    bias: Tensor,
    out: usize,
}

impl DenseLayer {
    fn build(b: &mut dyn ParamBuilder, path: &str, inp: usize, out: usize) -> Result<Self> {
        let weight = b.matrix(&join_path(path, WEIGHT), [out, inp], Init::KaimingUniform { fan_in: inp })?;
        if matches!(weight, Matrix::Packed(_)) {
            bail!(Config, "'{path}': vision weights must be dense (f32, f16, bf16 or q8), not ternary");
        }
        Ok(Self { weight, bias: b.tensor(&join_path(path, BIAS), &[out], Init::Zeros)?, out })
    }

    /// `x: [rows, in]` → `[rows, out]`.
    fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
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
struct LayerNorm {
    weight: Tensor,
    bias: Tensor,
}

impl LayerNorm {
    fn build(b: &mut dyn ParamBuilder, path: &str, size: usize) -> Result<Self> {
        Ok(Self {
            weight: b.tensor(&join_path(path, WEIGHT), &[size], Init::Ones)?,
            bias: b.tensor(&join_path(path, BIAS), &[size], Init::Zeros)?,
        })
    }

    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let (w, b) = (self.weight.data(), self.bias.data());
        let mut y = x.to_vec();
        par_rows(&mut y, w.len(), |_, row| {
            let n = row.len() as f32;
            let mean = row.iter().sum::<f32>() / n;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
            let inv = 1.0 / (var + LAYER_NORM_EPS).sqrt();
            for ((v, w), b) in row.iter_mut().zip(w.iter()).zip(b.iter()) {
                *v = (*v - mean) * inv * w + b;
            }
        });
        y
    }
}

impl Module for LayerNorm {
    fn own_params(&self) -> Vec<Param> {
        vec![Param::dense(WEIGHT, &self.weight), Param::dense(BIAS, &self.bias)]
    }
}

/// `f(row_index, row)` for every `width`-wide row of `x`, in parallel.
fn par_rows(x: &mut [f32], width: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let per_task = (1usize << 14).div_ceil(width.max(1)).max(1);
    pool::for_each_chunk(x, per_task * width, |c, chunk| {
        for (i, row) in chunk.chunks_mut(width).enumerate() {
            f(c * per_task + i, row);
        }
    });
}

/// Two-layer MLP `fc2(act(fc1(x)))`.
struct Mlp {
    fc1: DenseLayer,
    fc2: DenseLayer,
    act: VisionActivation,
}

impl Mlp {
    fn build(b: &mut dyn ParamBuilder, path: &str, inp: usize, hidden: usize, out: usize, act: VisionActivation) -> Result<Self> {
        Ok(Self {
            fc1: DenseLayer::build(b, &join_path(path, FC1), inp, hidden)?,
            fc2: DenseLayer::build(b, &join_path(path, FC2), hidden, out)?,
            act,
        })
    }

    fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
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
struct Rotary {
    cos: Vec<f32>,
    sin: Vec<f32>,
    half: usize,
}

impl Rotary {
    fn new(positions: &[(usize, usize)], head_dim: usize, theta: f32) -> Self {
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
struct Attention {
    qkv: DenseLayer,
    proj: DenseLayer,
    heads: usize,
    head_dim: usize,
}

impl Attention {
    fn forward(&self, x: &[f32], n: usize, rotary: &Rotary) -> Vec<f32> {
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
struct Block {
    norm1: LayerNorm,
    attn: Attention,
    norm2: LayerNorm,
    mlp: Mlp,
}

impl Block {
    fn build(b: &mut dyn ParamBuilder, path: &str, c: &VisionConfig) -> Result<Self> {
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

    fn forward(&self, x: &mut [f32], n: usize, rotary: &Rotary) {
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
struct Merger {
    norm: LayerNorm,
    mlp: Mlp,
}

impl Module for Merger {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        let mut c = vec![(NORM.into(), &self.norm as &dyn Module)];
        c.extend(self.mlp.children());
        c
    }
}

/// The vision tower: image patches → language-model token embeddings.
pub struct VisionModel {
    config: VisionConfig,
    patch_embed: DenseLayer,
    pos_embed: Tensor,
    blocks: ModuleList<Block>,
    merger: Merger,
}

impl VisionModel {
    /// Build the tower from parameters under `prefix` (e.g. `visual`).
    pub fn build(config: VisionConfig, b: &mut dyn ParamBuilder, prefix: &str) -> Result<Self> {
        config.validate()?;
        let c = &config;
        let path = |p: &str| join_path(prefix, p);
        let (h, merged) = (c.hidden_size, c.hidden_size * c.merge_unit());
        let patch_embed = DenseLayer::build(b, &path(PATCH_EMBED_PROJ), c.patch_dim(), h)?;
        let pos_embed =
            b.tensor(&join_path(&path(POS_EMBED), WEIGHT), &[c.num_position_embeddings, h], Init::Normal { mean: 0.0, std: 0.02 })?;
        let blocks = (0..c.depth).map(|i| Block::build(b, &path(&format!("{BLOCKS}.{i}")), c)).collect::<Result<Vec<_>>>()?;
        let merger = Merger {
            norm: LayerNorm::build(b, &path(&join_path(MERGER, NORM)), h)?,
            mlp: Mlp::build(b, &path(MERGER), merged, merged, c.out_hidden_size, VisionActivation::Gelu)?,
        };
        Ok(Self { patch_embed, pos_embed, blocks: ModuleList(blocks), merger, config })
    }

    pub fn config(&self) -> &VisionConfig {
        &self.config
    }

    /// Language-model embeddings `[tokens, out_hidden_size]` of one image.
    pub fn encode(&self, image: &ImagePatches) -> Result<Vec<f32>> {
        let c = &self.config;
        let (gh, gw, m) = (image.grid_h, image.grid_w, c.spatial_merge_size);
        let n = gh * gw;
        if n == 0 || !gh.is_multiple_of(m) || !gw.is_multiple_of(m) || image.pixels.len() != n * c.patch_dim() {
            bail!(Shape, "image patches do not match the vision tower: grid {gh}×{gw}, {} values", image.pixels.len());
        }
        let positions = patch_positions(gh, gw, m);
        let mut x = self.patch_embed.forward(&image.pixels, n);
        self.add_position_embeddings(&mut x, &positions, gh, gw);
        let rotary = Rotary::new(&positions, c.head_dim(), c.rope_theta);
        for block in self.blocks.iter() {
            block.forward(&mut x, n, &rotary);
        }
        let x = self.merger.norm.forward(&x);
        Ok(self.merger.mlp.forward(&x, n / c.merge_unit()))
    }

    /// Add the learned position table, resampled bilinearly (corners aligned)
    /// from its square grid to the image's `gh × gw` patch grid.
    fn add_position_embeddings(&self, x: &mut [f32], positions: &[(usize, usize)], gh: usize, gw: usize) {
        let h = self.config.hidden_size;
        let side = (self.config.num_position_embeddings as f64).sqrt() as usize;
        let (rows, cols) = (axis_taps(gh, side), axis_taps(gw, side));
        let table = self.pos_embed.data();
        par_rows(x, h, |p, out| {
            let (r, c) = positions[p];
            for &(ri, rw) in &rows[r] {
                for &(ci, cw) in &cols[c] {
                    let w = rw * cw;
                    let entry = &table[(ri * side + ci) * h..(ri * side + ci + 1) * h];
                    out.iter_mut().zip(entry).for_each(|(o, e)| *o += w * e);
                }
            }
        });
    }
}

/// Bilinear taps `(index, weight)` with aligned corners of every target
/// position `0..size` into a source axis of `side` entries (as
/// `F.interpolate(mode="bilinear", align_corners=True)`).
fn axis_taps(size: usize, side: usize) -> Vec<[(usize, f32); 2]> {
    (0..size)
        .map(|i| {
            let src = i as f32 * (side - 1) as f32 / (size.max(2) - 1) as f32;
            let floor = src.floor();
            let lo = floor as usize;
            [(lo.min(side - 1), 1.0 - (src - floor)), ((lo + 1).min(side - 1), src - floor)]
        })
        .collect()
}

impl Module for VisionModel {
    fn own_params(&self) -> Vec<Param> {
        vec![Param::dense(&join_path(POS_EMBED, WEIGHT), &self.pos_embed)]
    }

    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![(PATCH_EMBED_PROJ.into(), &self.patch_embed as &dyn Module), (BLOCKS.into(), &self.blocks), (MERGER.into(), &self.merger)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::InitBuilder;
    use crate::testing::{randn_vec, tiny_vision_config};

    fn tower() -> VisionModel {
        crate::rng::manual_seed(31);
        VisionModel::build(tiny_vision_config(false).vision.unwrap(), &mut InitBuilder, VISUAL).unwrap()
    }

    #[test]
    fn erf_and_gelu_are_accurate() {
        for (x, want) in [(0.0, 0.0), (0.5, 0.520_499_9), (1.0, 0.842_700_8), (-2.0, -0.995_322_3), (3.5, 0.999_999_3), (-6.0, -1.0)] {
            assert!((erf(x) - want).abs() < 2e-7, "erf({x}) = {}", erf(x));
        }
        // gelu_pytorch_tanh at a few points (torch reference values).
        for (x, want) in [(1.0, 0.841_191_9), (-0.5, -0.154_286), (3.0, 2.996_363_6), (-40.0, 0.0)] {
            assert!((VisionActivation::GeluTanh.apply(x) - want).abs() < 1e-6, "gelu_tanh({x})");
        }
        assert!((VisionActivation::Gelu.apply(1.0) - 0.841_344_8).abs() < 1e-6);
    }

    #[test]
    fn encoder_output_has_one_row_per_merge_window() {
        let t = tower();
        let c = t.config().clone();
        let (gh, gw) = (4, 6);
        let image = ImagePatches { pixels: randn_vec(gh * gw * c.patch_dim(), 1), grid_h: gh, grid_w: gw, merge: 2, hash: 0 };
        let out = t.encode(&image).unwrap();
        assert_eq!(out.len(), gh * gw / 4 * c.out_hidden_size);
        assert!(out.iter().all(|v| v.is_finite()));
        // Wrong sizes are refused.
        assert!(t.encode(&ImagePatches { grid_w: 5, ..image.clone() }).is_err());
        assert!(t.encode(&ImagePatches { pixels: vec![0.0; 3], ..image }).is_err());
        let names = t.parameter_names();
        for name in
            ["pos_embed.weight", "patch_embed.proj.bias", "blocks.0.attn.qkv.weight", "blocks.0.norm2.bias", "merger.linear_fc2.weight"]
        {
            assert!(names.contains(&name.to_string()), "{name}");
        }
        assert_eq!(t.num_parameters(), c.num_params());
    }

    #[test]
    fn blocked_attention_matches_a_naive_one() {
        let t = tower();
        let attn = &t.blocks[0].attn;
        let (n, h, d) = (37, attn.heads, attn.head_dim);
        let x = randn_vec(n * h * d, 2);
        // Positions (0, 0) do not rotate.
        let rotary = Rotary::new(&vec![(0, 0); n], d, 10_000.0);
        let got = attn.forward(&x, n, &rotary);
        let qkv = attn.qkv.forward(&x, n);
        let w = h * d;
        let mut out = vec![0.0; n * w];
        for head in 0..h {
            for i in 0..n {
                let q = &qkv[i * 3 * w + head * d..][..d];
                let mut p: Vec<f32> = (0..n)
                    .map(|j| q.iter().zip(&qkv[j * 3 * w + w + head * d..][..d]).map(|(a, b)| a * b).sum::<f32>() / (d as f32).sqrt())
                    .collect();
                softmax_inplace(&mut p);
                for (j, pj) in p.iter().enumerate() {
                    for k in 0..d {
                        out[i * w + head * d + k] += pj * qkv[j * 3 * w + 2 * w + head * d + k];
                    }
                }
            }
        }
        crate::testing::assert_close(&got, &attn.proj.forward(&out, n), 1e-4);
    }

    #[test]
    fn position_table_is_resampled_with_aligned_corners() {
        // 4 entries onto 7: the ends map onto the ends, the middle halfway.
        let taps = axis_taps(7, 4);
        assert_eq!(taps[0], [(0, 1.0), (1, 0.0)]);
        assert_eq!(taps[6], [(3, 1.0), (3, 0.0)]);
        assert_eq!(taps[3], [(1, 0.5), (2, 0.5)]);
        assert_eq!(axis_taps(1, 4), vec![[(0, 1.0), (1, 0.0)]]);
    }
}

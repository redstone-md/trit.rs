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
//! products and attention go through the cache-blocked [`tiled`](crate::kernels::tiled) kernels,
//! attention one block of queries at a time, so memory stays proportional
//! to the number of patches.

mod config;
mod layers;
#[cfg(test)]
mod tests;

pub use config::{VisionActivation, VisionConfig};
pub(in crate::models) use layers::layer_norm_row;

use crate::image::{patch_positions, ImagePatches};
use crate::nn::names::WEIGHT;
use crate::nn::{join_path, Init, Module, ModuleList, Param, ParamBuilder};
use crate::tensor::Tensor;
use crate::{bail, Result};
use layers::{par_rows, Block, DenseLayer, LayerNorm, Merger, Mlp, Rotary};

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

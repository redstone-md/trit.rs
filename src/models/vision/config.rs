//! Hyper-parameters and activations of the vision tower.

use serde::{Deserialize, Serialize};

use crate::image::{ImageProcessor, ImageProcessorConfig};
use crate::{bail, Result};

fn default_vision_theta() -> f32 {
    10_000.0
}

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

    pub(super) fn apply(self, x: f32) -> f32 {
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
pub(super) fn erf(x: f32) -> f32 {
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

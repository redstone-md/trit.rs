//! Rotary position embedding module.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::functional::{self as F, RopeTables};
use super::Module;
use crate::tensor::Tensor;

/// Context extension of rotary embeddings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum RopeScaling {
    /// YaRN (Peng et al. 2023), as in HuggingFace `rope_type: "yarn"`:
    /// frequencies below the `beta` correction range are interpolated by
    /// `factor`, those above kept, with a linear ramp between; `cos`/`sin`
    /// are multiplied by `attention_factor`.
    Yarn { factor: f32, original_max_positions: usize, beta_fast: f32, beta_slow: f32, attention_factor: f32, truncate: bool },
}

impl RopeScaling {
    /// YaRN with HuggingFace's defaults for the unspecified parameters.
    pub fn yarn(factor: f32, original_max_positions: usize) -> Self {
        Self::Yarn {
            factor,
            original_max_positions,
            beta_fast: 32.0,
            beta_slow: 1.0,
            attention_factor: if factor <= 1.0 { 1.0 } else { 0.1 * factor.ln() + 1.0 },
            truncate: true,
        }
    }

    /// Rotation frequencies of a `head_dim`-wide head and the `cos`/`sin` gain.
    pub fn frequencies(scaling: Option<&Self>, head_dim: usize, theta: f32) -> (Vec<f32>, f32) {
        let base: Vec<f32> = (0..head_dim / 2).map(|i| 1.0 / theta.powf((2 * i) as f32 / head_dim as f32)).collect();
        match scaling {
            None => (base, 1.0),
            Some(&Self::Yarn { factor, original_max_positions, beta_fast, beta_slow, attention_factor, truncate }) => {
                let dim = head_dim as f32;
                let correction = |rotations: f32| {
                    dim * (original_max_positions as f32 / (rotations * 2.0 * std::f32::consts::PI)).ln() / (2.0 * theta.ln())
                };
                let (mut low, mut high) = (correction(beta_fast), correction(beta_slow));
                if truncate {
                    (low, high) = (low.floor(), high.ceil());
                }
                let (low, high) = (low.max(0.0), high.min(dim - 1.0));
                let span = if low == high { 0.001 } else { high - low };
                let freqs = base
                    .iter()
                    .enumerate()
                    .map(|(i, &f)| {
                        let extrapolate = 1.0 - ((i as f32 - low) / span).clamp(0.0, 1.0);
                        f / factor * (1.0 - extrapolate) + f * extrapolate
                    })
                    .collect();
                (freqs, attention_factor)
            }
        }
    }
}

/// Multimodal rotary embedding (M-RoPE of Qwen2-VL, Qwen3-VL and Qwen3.5):
/// every token has a temporal, a height and a width position, and the
/// rotary frequencies are divided among the three. Text tokens use one
/// position thrice, which is ordinary RoPE.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mrope {
    /// Frequencies (pairs of dimensions) driven by the temporal, height and width positions.
    pub section: [usize; 3],
    /// Height and width frequencies alternate with temporal ones (`t h w t h w …`,
    /// Qwen3-VL / Qwen3.5) instead of forming contiguous sections (Qwen2-VL).
    #[serde(default)]
    pub interleaved: bool,
}

impl Mrope {
    /// Position axis (0 = t, 1 = h, 2 = w) of each of `half` frequencies.
    pub fn axes(&self, half: usize) -> Vec<u8> {
        let [t, h, w] = self.section;
        (0..half)
            .map(|i| match self.interleaved {
                true if i % 3 == 1 && i < 3 * h => 1,
                true if i % 3 == 2 && i < 3 * w => 2,
                true => 0,
                false if i < t => 0,
                false if i < t + h => 1,
                false if i < t + h + w => 2,
                false => 0,
            })
            .collect()
    }
}

/// Rotary positions of the tokens of a forward pass.
#[derive(Debug, Clone, Copy)]
pub enum Positions<'a> {
    /// Consecutive positions from this one (every text token).
    From(usize),
    /// `[t, h, w]` of every token (multimodal prompts, see [`Mrope`]).
    Grid(&'a [[u32; 3]]),
}

/// Rotary position embedding with cached `cos`/`sin` tables.
#[derive(Clone)]
pub struct RotaryEmbedding {
    tables: Arc<RopeTables>,
    /// Position axis of every frequency under M-RoPE.
    axes: Option<Arc<Vec<u8>>>,
}

impl RotaryEmbedding {
    pub fn new(head_dim: usize, max_positions: usize, theta: f32) -> Self {
        Self::with_scaling(head_dim, max_positions, theta, None)
    }

    /// Rotation of the first `rotary_dim` dimensions of every head (all of them
    /// unless the model uses partial rotary embeddings).
    pub fn with_scaling(rotary_dim: usize, max_positions: usize, theta: f32, scaling: Option<&RopeScaling>) -> Self {
        assert!(rotary_dim.is_multiple_of(2), "rotary embedding needs an even dimension");
        let (freqs, gain) = RopeScaling::frequencies(scaling, rotary_dim, theta);
        Self { tables: Arc::new(RopeTables::from_frequencies(&freqs, max_positions, gain)), axes: None }
    }

    /// GPT-J-style interleaved rotation of a full head: pairs `(0, 1)`,
    /// `(2, 3)`, … — unlike the rotate-half layout — as in the rope slice of
    /// MLA (GLM-5, DeepSeek, Kimi).
    pub fn interleaved(head_dim: usize, max_positions: usize, theta: f32) -> Self {
        Self::interleaved_scaled(head_dim, max_positions, theta, None)
    }

    /// Interleaved rotation with YaRN-scaled frequencies when `scaling` is
    /// given. The tables deliberately keep a unit gain: MLA applies the
    /// attention factor to the softmax scale instead, because in the absorbed
    /// form the non-rotary dimensions cannot carry any of it.
    pub fn interleaved_scaled(head_dim: usize, max_positions: usize, theta: f32, scaling: Option<&RopeScaling>) -> Self {
        assert!(head_dim.is_multiple_of(2), "rotary embedding needs an even dimension");
        let (freqs, _) = RopeScaling::frequencies(scaling, head_dim, theta);
        Self { tables: Arc::new(RopeTables::from_frequencies(&freqs, max_positions, 1.0)), axes: None }
    }

    /// Attention gain of the scaling (1.0 without YaRN): multiply softmax scales by its square.
    pub fn attention_gain(scaling: Option<&RopeScaling>) -> f32 {
        match scaling {
            Some(RopeScaling::Yarn { attention_factor, .. }) => *attention_factor,
            None => 1.0,
        }
    }

    /// Rotate `x: [B, T, H, D]` with interleaved pair layout `(0,1), (2,3), …`.
    /// Self-contained (no gradient: MLA paths are inference-only).
    pub fn apply_interleaved(&self, x: &Tensor, start: usize) -> Tensor {
        assert_eq!(x.ndim(), 4, "rope expects [B, T, H, D]");
        let half = self.tables.half;
        assert_eq!(x.size(3), 2 * half, "interleaved rope covers the whole head");
        let (seq, heads, d) = (x.size(1), x.size(2), x.size(3));
        let mut out = x.to_vec();
        let cos = &self.tables.cos;
        let sin = &self.tables.sin;
        for (r, row) in out.chunks_mut(heads * d).enumerate() {
            let pos = start + r % seq;
            let (c, s) = (&cos[pos * half..(pos + 1) * half], &sin[pos * half..(pos + 1) * half]);
            for head in row.chunks_mut(d) {
                for i in 0..half {
                    let (a, b) = (head[2 * i], head[2 * i + 1]);
                    head[2 * i] = a * c[i] - b * s[i];
                    head[2 * i + 1] = b * c[i] + a * s[i];
                }
            }
        }
        Tensor::from_vec(out, x.shape().clone())
    }

    /// Gemma 4 "proportional" frequencies of full layers: the first
    /// `int(factor * head_dim / 2)` frequency slots rotate with the spectrum of
    /// the full `head_dim` (exponent denominator `head_dim`, not the rotary
    /// width), the remaining slots are zero-frequency passthrough. Because the
    /// rotation pairs span the whole head (`i` with `i + head_dim/2`), this is
    /// a full-width table with a zero tail — not a contiguous partial block.
    pub fn proportional(head_dim: usize, max_positions: usize, theta: f32, factor: f32) -> Self {
        assert!(head_dim.is_multiple_of(2), "rotary embedding needs an even dimension");
        let rotated = (factor * head_dim as f32 / 2.0) as usize;
        let half = head_dim / 2;
        let freqs: Vec<f32> = (0..half)
            .map(|i| if i < rotated { 1.0 / theta.powf((2 * i) as f32 / head_dim as f32) } else { 0.0 })
            .collect();
        Self { tables: Arc::new(RopeTables::from_frequencies(&freqs, max_positions, 1.0)), axes: None }
    }

    /// Divide the frequencies among `[t, h, w]` positions (no-op for `None`).
    pub fn with_mrope(mut self, mrope: Option<&Mrope>) -> Self {
        self.axes = mrope.map(|m| Arc::new(m.axes(self.tables.half)));
        self
    }

    pub fn max_positions(&self) -> usize {
        self.tables.max_positions
    }

    /// Rotate `x: [B, T, H, D]` for positions `start..start + T`.
    pub fn apply(&self, x: &Tensor, start: usize) -> Tensor {
        F::rope(x, &self.tables, start)
    }

    /// Rotate `x: [1, T, H, D]` for `positions`. Grid positions are an
    /// inference-only path (no gradient); without M-RoPE only their first
    /// (temporal) component is used.
    pub fn apply_at(&self, x: &Tensor, positions: &Positions<'_>) -> Tensor {
        match positions {
            Positions::From(start) => self.apply(x, *start),
            Positions::Grid(grid) => {
                assert_eq!(x.ndim(), 4, "rope expects [B, T, H, D]");
                let mut out = x.to_vec();
                let axes = self.axes.as_deref().map_or(&[][..], |a| a.as_slice());
                self.tables.rotate_grid(&mut out, grid, x.size(2), x.size(3), axes);
                Tensor::from_vec(out, x.shape().clone())
            }
        }
    }
}

impl Module for RotaryEmbedding {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proportional_frequencies_rotate_leading_slots_only() {
        // Gemma 4 global layers: head_dim 512, factor 0.25, theta 1e6.
        let rope = RotaryEmbedding::proportional(16, 32, 1e6, 0.25);
        // rotated slots: int(0.25 * 16 / 2) = 2 of 8 frequency pairs.
        let x = Tensor::ones([1, 1, 1, 16]);
        let y = rope.apply(&x, 1).to_vec();
        // Passthrough slots (pairs 2..8, i.e. dims 2..7 and 10..15) are identity.
        for &d in &[2usize, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15] {
            assert_eq!(y[d], 1.0, "dim {d} must passthrough");
        }
        // Rotated pair 0: angle theta^0 * pos = 1 → (cos1 - sin1, cos1 + sin1).
        let (c, sn) = (1f32.cos(), 1f32.sin());
        assert!((y[0] - (c - sn)).abs() < 1e-6, "{}", y[0]);
        assert!((y[8] - (c + sn)).abs() < 1e-6, "{}", y[8]);
        // Pair 1: frequency theta^(-2/16), angle = pos * freq.
        let angle = 1e6f32.powf(-2.0 / 16.0);
        let (c, sn) = (angle.cos(), angle.sin());
        assert!((y[1] - (c - sn)).abs() < 1e-5, "{} vs {}", y[1], c - sn);
        assert!((y[9] - (c + sn)).abs() < 1e-5, "{} vs {}", y[9], c + sn);
    }

    #[test]
    fn mrope_axes_interleave_or_split() {
        // Qwen3.5: 32 frequencies, sections [11, 11, 10], interleaved.
        let axes = Mrope { section: [11, 11, 10], interleaved: true }.axes(32);
        assert_eq!(&axes[..7], &[0, 1, 2, 0, 1, 2, 0]);
        assert_eq!(axes.iter().filter(|&&a| a == 1).count(), 11);
        assert_eq!(axes.iter().filter(|&&a| a == 2).count(), 10);
        assert_eq!(&axes[29..], &[2, 0, 1]);
        let split = Mrope { section: [2, 1, 1], interleaved: false }.axes(5);
        assert_eq!(split, [0, 0, 1, 2, 0]);
    }

    #[test]
    fn equal_grid_positions_are_plain_rope() {
        let rope = RotaryEmbedding::new(8, 32, 10_000.0).with_mrope(Some(&Mrope { section: [2, 1, 1], interleaved: true }));
        let x = Tensor::randn([1, 3, 2, 8]);
        let plain = rope.apply(&x, 5);
        let grid = rope.apply_at(&x, &Positions::Grid(&[[5; 3], [6; 3], [7; 3]]));
        assert!(grid.allclose(&plain, 1e-6, 1e-6));
        // Different height and width positions rotate differently.
        let image = rope.apply_at(&x, &Positions::Grid(&[[5, 5, 9], [6, 6, 6], [7, 7, 7]]));
        assert!(!image.allclose(&plain, 1e-3, 1e-3));
        assert!(image.narrow(1, 1, 2).allclose(&plain.narrow(1, 1, 2), 1e-6, 1e-6));
    }
}

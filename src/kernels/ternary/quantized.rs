//! Int8 activations laid out for the ternary kernels.

use rayon::prelude::*;

use crate::kernels::par::PAR_ELEMS;
use crate::kernels::planar2::{ScaledToken, SCALE_PAD};
use crate::quant::{quantize_row_i8, ActQuant, PackedTernary, TernaryLayout, PLANAR_BLOCK};

/// Activations quantised to int8, padded to whole `Planar2` blocks, with one
/// scale per token ([`ActQuant::Token`]) or per 128-element block
/// ([`ActQuant::Block`]) and the level sums (for the `w + 1` code offset of
/// `Planar2`), laid out for the [`planar2`] tile kernels.
///
/// [`planar2`]: crate::kernels::planar2
pub struct QuantizedRows {
    values: Vec<i8>,
    /// Scale of every block (the token scale repeated in `Token` mode),
    /// `scale_stride` per token, zero padded.
    scales: Vec<f32>,
    /// `scale · Σ q` of every block, laid out like `scales`.
    offsets: Vec<f32>,
    /// `Σ q` of every token.
    pub(super) sums: Vec<i32>,
    pub width: usize,
    pub(super) stride: usize,
    /// Blocks per token rounded up to [`SCALE_PAD`].
    pub(super) scale_stride: usize,
    mode: ActQuant,
}

impl QuantizedRows {
    /// Quantise `[tokens, width]` activations per token (BitNet b1.58).
    pub fn quantize(x: &[f32], width: usize) -> Self {
        Self::quantize_with(x, width, ActQuant::Token)
    }

    /// Quantise `[tokens, width]` activations with scales per `mode`
    /// (`ActQuant::None` is treated as `Token`).
    pub fn quantize_with(x: &[f32], width: usize, mode: ActQuant) -> Self {
        let mode = if mode == ActQuant::Block { ActQuant::Block } else { ActQuant::Token };
        let tokens = x.len() / width.max(1);
        let stride = TernaryLayout::Planar2.padded_cols(width);
        let scale_stride = (stride / PLANAR_BLOCK).next_multiple_of(SCALE_PAD);
        let group = mode.group(width);
        let mut values = vec![0i8; tokens * stride];
        let mut scales = vec![0.0f32; tokens * scale_stride];
        let mut offsets = vec![0.0f32; tokens * scale_stride];
        // One token: levels, then the scale and offset of every block; returns `Σ q`.
        let token = |((t, q), (s, o)): ((usize, &mut [i8]), BlockScales)| -> i32 {
            let row = &x[t * width..(t + 1) * width];
            let group_scales: Vec<f32> =
                row.chunks(group).zip(q[..width].chunks_mut(group)).map(|(part, out)| quantize_row_i8(part, out)).collect();
            let mut sum = 0;
            for (b, ((s, o), block)) in s.iter_mut().zip(o).zip(q.chunks(PLANAR_BLOCK)).enumerate() {
                let block_sum: i32 = block.iter().map(|&v| v as i32).sum();
                *s = group_scales[b * PLANAR_BLOCK / group];
                *o = *s * block_sum as f32;
                sum += block_sum;
            }
            sum
        };
        let sums = if x.len() >= PAR_ELEMS {
            let blocks = scales.par_chunks_mut(scale_stride).zip(offsets.par_chunks_mut(scale_stride));
            values.par_chunks_mut(stride).enumerate().zip(blocks).map(token).collect()
        } else {
            let blocks = scales.chunks_mut(scale_stride).zip(offsets.chunks_mut(scale_stride));
            values.chunks_mut(stride).enumerate().zip(blocks).map(token).collect()
        };
        Self { values, scales, offsets, sums, width, stride, scale_stride, mode }
    }

    pub fn tokens(&self) -> usize {
        self.sums.len()
    }

    pub fn mode(&self) -> ActQuant {
        self.mode
    }

    /// Dequantisation scale of token `t`, block `b`.
    #[inline]
    pub fn scale(&self, t: usize, b: usize) -> f32 {
        self.scales[t * self.scale_stride + b]
    }

    /// Levels of row `t` (exactly `width` values).
    pub fn row(&self, t: usize) -> &[i8] {
        &self.padded_row(t)[..self.width]
    }

    /// Levels of row `t` including the zero padding.
    pub fn padded_row(&self, t: usize) -> &[i8] {
        &self.values[t * self.stride..(t + 1) * self.stride]
    }

    /// Dequantisation scales of every block of token `t` (`scale_stride` values).
    pub fn scales_of(&self, t: usize) -> &[f32] {
        &self.scales[t * self.scale_stride..(t + 1) * self.scale_stride]
    }

    /// `scale · Σ q` offsets of every block of token `t`, laid out like the scales.
    pub fn offsets_of(&self, t: usize) -> &[f32] {
        &self.offsets[t * self.scale_stride..(t + 1) * self.scale_stride]
    }

    /// Block-scaled operands of token `t` for the [`planar2`] tile kernels.
    ///
    /// [`planar2`]: crate::kernels::planar2
    pub(super) fn scaled_token(&self, t: usize) -> ScaledToken<'_> {
        let scales = t * self.scale_stride..(t + 1) * self.scale_stride;
        ScaledToken { x: self.padded_row(t), scales: &self.scales[scales.clone()], offsets: &self.offsets[scales] }
    }
}

/// Scales and offsets of the blocks of one token (see [`QuantizedRows`]).
type BlockScales<'a> = (&'a mut [f32], &'a mut [f32]);

/// Whether `x · Wᵀ` needs per-block scales (else one scale per token and matrix).
pub(super) fn blockwise(x: &QuantizedRows, w: &PackedTernary) -> bool {
    x.mode == ActQuant::Block || w.block_scales().is_some()
}

//! Int8 activations laid out for the ternary kernels.

use std::ops::Range;

use crate::kernels::par::PAR_ELEMS;
use crate::kernels::planar2::{ScaledToken, SCALE_PAD};
use crate::kernels::pool;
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
        let mut sums = vec![0i32; tokens];
        // Both passes run per token, on the pool for large batches.
        let par = x.len() >= PAR_ELEMS;
        // Levels and the scale of every block.
        each_token(par, &mut values, stride, &mut scales, scale_stride, |t, q, s| {
            let row = &x[t * width..(t + 1) * width];
            for (b, (part, out)) in row.chunks(group).zip(q[..width].chunks_mut(group)).enumerate() {
                let scale = quantize_row_i8(part, out);
                let blocks = b * group / PLANAR_BLOCK..((b + 1) * group).div_ceil(PLANAR_BLOCK);
                s[blocks].fill(scale);
            }
        });
        // `s · Σ q` of every block, and `Σ q` of the token.
        each_token(par, &mut offsets, scale_stride, &mut sums, 1, |t, o, sum| {
            let (q, s) = (&values[t * stride..(t + 1) * stride], &scales[t * scale_stride..]);
            for ((o, &s), block) in o.iter_mut().zip(s).zip(q.chunks(PLANAR_BLOCK)) {
                let block_sum: i32 = block.iter().map(|&v| v as i32).sum();
                *o = s * block_sum as f32;
                sum[0] += block_sum;
            }
        });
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

    /// Every operand of the tokens `tokens`, laid out as in the whole batch
    /// (for kernels that take a run of tokens at once, such as the GPU's).
    pub fn operands(&self, tokens: Range<usize>) -> RowOperands<'_> {
        let blocks = tokens.start * self.scale_stride..tokens.end * self.scale_stride;
        RowOperands {
            levels: &self.values[tokens.start * self.stride..tokens.end * self.stride],
            scales: &self.scales[blocks.clone()],
            offsets: &self.offsets[blocks],
            sums: &self.sums[tokens],
            stride: self.stride,
            scale_stride: self.scale_stride,
        }
    }

    /// Block-scaled operands of token `t` for the [`planar2`] tile kernels.
    ///
    /// [`planar2`]: crate::kernels::planar2
    pub(super) fn scaled_token(&self, t: usize) -> ScaledToken<'_> {
        let scales = t * self.scale_stride..(t + 1) * self.scale_stride;
        ScaledToken { x: self.padded_row(t), scales: &self.scales[scales.clone()], offsets: &self.offsets[scales] }
    }
}

/// The operands of a run of tokens of [`QuantizedRows`] (see
/// [`QuantizedRows::operands`]).
#[derive(Clone, Copy, Debug)]
pub struct RowOperands<'a> {
    /// Int8 levels, `stride` per token, zero padded to whole blocks.
    pub levels: &'a [i8],
    /// Activation scale of every block, `scale_stride` per token.
    pub scales: &'a [f32],
    /// `scale · Σ q` of every block, laid out like `scales`.
    pub offsets: &'a [f32],
    /// `Σ q` of every token.
    pub sums: &'a [i32],
    /// Levels per token (the width padded to whole 128-column blocks).
    pub stride: usize,
    /// Scales per token (the blocks rounded up to [`SCALE_PAD`]).
    pub scale_stride: usize,
}

/// Whether `x · Wᵀ` needs per-block scales (else one scale per token and matrix).
pub(super) fn blockwise(x: &QuantizedRows, w: &PackedTernary) -> bool {
    x.mode == ActQuant::Block || w.block_scales().is_some()
}

/// `f(t, a_t, b_t)` for every token `t` of two per-token buffers (`ca` and
/// `cb` elements per token), on the pool when `par`.
fn each_token<A: Send, B: Send>(par: bool, a: &mut [A], ca: usize, b: &mut [B], cb: usize, f: impl Fn(usize, &mut [A], &mut [B]) + Sync) {
    if par {
        pool::for_each_chunk_pair(a, ca, b, cb, f);
    } else {
        a.chunks_mut(ca.max(1)).zip(b.chunks_mut(cb.max(1))).enumerate().for_each(|(t, (a, b))| f(t, a, b));
    }
}

//! Input gradients through frozen ternary weights: `dx += dy · W`.
//!
//! A LoRA step back-propagates through every frozen projection and the tied
//! vocabulary head, so this product is most of a fine-tuning step. It is a
//! deep GEMM (`tokens × out` times `out × in`), run by the cache-blocked
//! [`tiled`] kernel with `Wᵀ` as its right operand. Panels of [`NR`] input
//! columns by `KC` weight rows are decoded straight from the 2-bit codes
//! while they are packed: a panel that starts on a multiple of [`NR`] covers
//! consecutive codes of one bit pair of one byte run, and one 128-column scale
//! block, so each of its rows is a byte slice shifted, masked and scaled once.
//! The panel holds exactly the dequantised weights, and the result differs
//! from the row-by-row kernel only in the order of the sums.
//!
//! [`NR`]: tiled::NR

use super::Isa;
use crate::dtype::Half;
use crate::kernels::half;
use crate::kernels::tiled::{self, Kernel, PanelSource, NR};
use crate::kernels::vector::axpy;
use crate::quant::{PackedTernary, TernaryLayout, PLANAR_BLOCK_BYTES, SCALE_BLOCK};

// A panel starting on a multiple of `NR` stays inside one byte run of one bit pair.
const _: () = assert!(PLANAR_BLOCK_BYTES.is_multiple_of(NR));

/// `dx += dy · W` on the kernels of `isa`: the tiled product for `Planar2`
/// weights, the row-by-row kernel for other layouts.
pub(super) fn matmul_transposed_with(isa: Isa, dy: &[f32], tokens: usize, w: &PackedTernary, dx: &mut [f32]) {
    if w.layout() != TernaryLayout::Planar2 {
        return matmul_transposed_rows(dy, tokens, w, dx);
    }
    let kernel = if isa == Isa::Scalar { Kernel::Portable } else { Kernel::Best };
    let simd = cfg!(target_arch = "x86_64") && kernel == Kernel::Best && half::has_simd();
    matmul_transposed_tiled(dy, tokens, w, dx, kernel, simd);
}

/// `dx += dy · W` for `Planar2` weights on the tiled `kernel`, decoding
/// panels with AVX2 + F16C if `simd` (which the CPU must support).
pub(super) fn matmul_transposed_tiled(dy: &[f32], tokens: usize, w: &PackedTernary, dx: &mut [f32], kernel: Kernel, simd: bool) {
    assert_eq!(w.layout(), TernaryLayout::Planar2, "the tiled kernel decodes Planar2 codes");
    assert!(!simd || half::has_simd(), "AVX2 panel decoding is not available on this CPU");
    tiled::matmul_add(dy, tokens, &Transposed { w, simd }, dx, kernel);
}

/// `dx += dy · W` one weight row at a time: every task dequantises the whole
/// matrix and adds each row, scaled by the gradients of its tokens, to their
/// input gradients. Any layout; the reference of the tiled kernel.
pub(super) fn matmul_transposed_rows(dy: &[f32], tokens: usize, w: &PackedTernary, dx: &mut [f32]) {
    use rayon::prelude::*;
    let (out, inp) = w.shape();
    assert_eq!(dy.len(), tokens * out, "output gradient has wrong size");
    assert_eq!(dx.len(), tokens * inp, "input gradient has wrong size");
    let per_task = tokens.div_ceil(rayon::current_num_threads()).max(1);
    dx.par_chunks_mut(per_task * inp).enumerate().for_each(|(c, chunk)| {
        let t0 = c * per_task;
        let (mut levels, mut row) = (vec![0i8; inp], vec![0.0f32; inp]);
        for j in 0..out {
            w.dequantize_row(j, &mut levels, &mut row);
            for (tt, dst) in chunk.chunks_mut(inp).enumerate() {
                let g = dy[(t0 + tt) * out + j];
                if g != 0.0 {
                    axpy(g, &row, dst);
                }
            }
        }
    });
}

/// `Wᵀ` of a `Planar2` matrix as the right operand of [`tiled`] products:
/// `B[i][j] = W[j][i]`, scales applied.
struct Transposed<'a> {
    w: &'a PackedTernary,
    /// Decode panels with AVX2 + F16C.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    simd: bool,
}

impl PanelSource for Transposed<'_> {
    fn rows(&self) -> usize {
        self.w.cols()
    }

    fn depth(&self) -> usize {
        self.w.rows()
    }

    /// Panels must start on a multiple of [`NR`], as every panel of
    /// [`tiled::matmul_add`] does.
    fn pack(&self, i0: usize, width: usize, j0: usize, depth: usize, panel: &mut [f32]) {
        assert!(i0.is_multiple_of(NR), "ternary panels start on a multiple of {NR} columns, not at {i0}");
        let w = self.w;
        let at = TernaryLayout::Planar2.locate(i0);
        let scales = RowScales { scale: w.scale(), run: w.block_scale_run(j0, depth), blocks: w.blocks(), block: i0 / SCALE_BLOCK };
        #[cfg(target_arch = "x86_64")]
        if self.simd {
            // SAFETY: `simd` is only set when AVX2, FMA and F16C are available.
            return unsafe { pack_avx2(w, &scales, at, j0, depth, panel) };
        }
        for (kk, dst) in panel.as_chunks_mut::<NR>().0.iter_mut().take(depth).enumerate() {
            decode(&w.row(j0 + kk)[at.0..at.0 + width], at.1, scales.get(kk), &mut dst[..width]);
        }
    }
}

/// Effective scales (tensor scale × block scale) of the rows `j0..` of a
/// panel, whose columns lie in scale block `block`.
struct RowScales<'a> {
    scale: f32,
    /// `f16` block scales of the rows from `j0` on, if any.
    run: Option<&'a [u8]>,
    blocks: usize,
    block: usize,
}

impl RowScales<'_> {
    /// Bits of the `f16` block scale of row `j0 + kk`.
    #[inline]
    fn bits(&self, kk: usize) -> Option<u16> {
        let at = 2 * (kk * self.blocks + self.block);
        self.run.map(|run| u16::from_le_bytes([run[at], run[at + 1]]))
    }

    #[inline]
    fn get(&self, kk: usize) -> f32 {
        self.bits(kk).map_or(self.scale, |bits| self.scale * Half::F16.decode(bits))
    }
}

/// `out[c] = (((codes[c] >> shift) & 0b11) − 1) · scale`: weights of one
/// bit pair of a `Planar2` byte run (codes `w + 1`).
#[inline]
fn decode(codes: &[u8], shift: u32, scale: f32, out: &mut [f32]) {
    for (o, &b) in out.iter_mut().zip(codes) {
        *o = (((b >> shift) & 0b11) as f32 - 1.0) * scale;
    }
}

/// [`Transposed::pack`] of a panel starting on a multiple of [`NR`] with
/// AVX2: one 16-byte load, shift and mask give the codes of a whole row
/// (columns past the matrix decode the zero padding).
///
/// # Safety
/// The CPU must support AVX2, FMA and F16C.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn pack_avx2(w: &PackedTernary, scales: &RowScales<'_>, (byte, shift): (usize, u32), j0: usize, depth: usize, panel: &mut [f32]) {
    use std::arch::x86_64::*;
    let (count, mask, one) = (_mm_cvtsi32_si128(shift as i32), _mm_set1_epi8(0b11), _mm256_set1_ps(1.0));
    for (kk, dst) in panel.as_chunks_mut::<NR>().0.iter_mut().take(depth).enumerate() {
        let codes = &w.row(j0 + kk)[byte..byte + NR];
        let v = _mm_and_si128(_mm_srl_epi16(_mm_loadu_si128(codes.as_ptr().cast()), count), mask);
        let s = scales.bits(kk).map_or(scales.scale, |bits| scales.scale * _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32))));
        let s = _mm256_set1_ps(s);
        for (half, v) in [v, _mm_unpackhi_epi64(v, v)].into_iter().enumerate() {
            let x = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v)), one);
            _mm256_storeu_ps(dst.as_mut_ptr().add(8 * half), _mm256_mul_ps(x, s));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "start on a multiple")]
    fn panels_start_on_a_multiple_of_nr() {
        let w = PackedTernary::from_ternary(&[1, 0, -1].repeat(40), 3, 40, 1.0, TernaryLayout::Planar2).unwrap();
        let mut panel = [0.0; tiled::KC * NR];
        Transposed { w: &w, simd: false }.pack(3, 13, 0, 3, &mut panel);
    }
}

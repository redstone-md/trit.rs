//! Products with [`CodebookMatrix`] weights: the activations are quantised to
//! int8 with one scale per 128 values, every superblock is unpacked once into
//! the first-level cache and reduced with integer arithmetic for all tokens.

use std::sync::Arc;

use super::par::grouped_outputs;
use super::ternary::{isa, Isa, QuantizedRows};
use crate::quant::{ActQuant, CodebookMatrix, Levels, CODEBOOK_BLOCK, FACTOR_GROUP, PLANAR_BLOCK};

/// Activation scales per superblock.
const ACT_SCALES: usize = CODEBOOK_BLOCK / PLANAR_BLOCK;
/// How [`QuantizedRows`] are quantised for these products.
pub const ACTIVATIONS: ActQuant = ActQuant::Block;

/// `[tokens, rows]` outputs of several `(activations, matrix)` pairs, each
/// with its own tokens, in one parallel pass.
pub fn matmul_grouped(pairs: &[(&QuantizedRows, &Arc<CodebookMatrix>)]) -> Vec<Vec<f32>> {
    matmul_grouped_with(isa(), pairs)
}

fn matmul_grouped_with(isa: Isa, pairs: &[(&QuantizedRows, &Arc<CodebookMatrix>)]) -> Vec<Vec<f32>> {
    assert!(pairs.iter().all(|(x, w)| x.width == w.cols()), "activation width mismatch");
    let shapes: Vec<_> = pairs.iter().map(|(x, w)| (w.rows(), w.cols(), x.tokens())).collect();
    grouped_outputs(&shapes, |p, first, out| {
        let (x, w) = pairs[p];
        for (i, col) in out.chunks_exact_mut(x.tokens()).enumerate() {
            row_outputs(isa, x, w, first + i, col);
        }
    })
}

/// Output `j` of every token.
fn row_outputs(isa: Isa, x: &QuantizedRows, w: &CodebookMatrix, j: usize, col: &mut [f32]) {
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 | Isa::AvxVnni | Isa::Avx512Vnni => {
            assert!(isa.supported());
            // SAFETY: each of these instruction sets includes AVX2 and FMA.
            unsafe { row_avx2(x, w, j, col) }
        }
        _ => row_with(x, w, j, col, dot_scalar),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn row_avx2(x: &QuantizedRows, w: &CodebookMatrix, j: usize, col: &mut [f32]) {
    // SAFETY: the caller's CPU has AVX2 and FMA.
    row_with(x, w, j, col, |levels, x, scales| unsafe { dot_avx2(levels, x, scales) })
}

#[inline(always)]
fn row_with(
    x: &QuantizedRows,
    w: &CodebookMatrix,
    j: usize,
    col: &mut [f32],
    dot: impl Fn(&Levels, &[i8; CODEBOOK_BLOCK], &[f32; ACT_SCALES]) -> f32,
) {
    col.fill(0.0);
    let codebook = w.codebook();
    let mut levels = Levels::ZERO;
    for (b, block) in w.row(j).chunks_exact(codebook.block_bytes()).enumerate() {
        let scale = codebook.decode(block, &mut levels);
        for (t, y) in col.iter_mut().enumerate() {
            let q = &x.padded_row(t).as_chunks().0[b];
            *y += scale * dot(&levels, q, &x.scales_of(t).as_chunks().0[b]);
        }
    }
}

/// `Σ scale · Σ factor · Σ level · x` over a superblock.
#[inline(always)]
fn dot_scalar(w: &Levels, x: &[i8; CODEBOOK_BLOCK], scales: &[f32; ACT_SCALES]) -> f32 {
    const GROUPS: usize = PLANAR_BLOCK / FACTOR_GROUP;
    let groups = w.levels.as_chunks::<{ FACTOR_GROUP / 8 }>().0.iter().zip(x.as_chunks::<FACTOR_GROUP>().0);
    let mut sums = [0i32; ACT_SCALES];
    for (g, ((w8, x8), &factor)) in groups.zip(&w.factors).enumerate() {
        let w8 = w8.iter().flat_map(|word| word.to_le_bytes());
        let sum: i32 = w8.zip(x8).map(|(w, &x)| i32::from(i16::from(w as i8) * i16::from(x))).sum();
        sums[g / GROUPS] += sum * i32::from(factor);
    }
    sums.iter().zip(scales).map(|(&s, scale)| s as f32 * scale).sum()
}

/// # Safety
/// The CPU must support AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(w: &Levels, x: &[i8; CODEBOOK_BLOCK], scales: &[f32; ACT_SCALES]) -> f32 {
    use std::arch::x86_64::*;
    const LANE: usize = 32;
    let mut total = _mm256_setzero_ps();
    for (half, scale) in scales.iter().enumerate() {
        let mut sum = _mm256_setzero_si256();
        for i in (half * PLANAR_BLOCK..(half + 1) * PLANAR_BLOCK).step_by(LANE) {
            // SAFETY: `i + 32 <= 256`, and 2 factors belong to 32 levels.
            let (levels, q, factors) = unsafe {
                (
                    _mm256_load_si256(w.levels.as_ptr().add(i / 8).cast()),
                    _mm256_loadu_si256(x.as_ptr().add(i).cast()),
                    _mm256_set_m128i(
                        _mm_set1_epi16(*w.factors.as_ptr().add(i / FACTOR_GROUP + 1)),
                        _mm_set1_epi16(*w.factors.as_ptr().add(i / FACTOR_GROUP)),
                    ),
                )
            };
            // Neither side holds -128, so a pair sums to at most 2 · 127².
            let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(levels), _mm256_sign_epi8(q, levels));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, factors));
        }
        total = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_set1_ps(*scale), total);
    }
    let s = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)))
}

/// `dx += dy · W`.
pub fn matmul_transposed(dy: &[f32], tokens: usize, w: &CodebookMatrix, dx: &mut [f32]) {
    super::vector::accumulate_rows(dy, tokens, w.shape(), |r, out| w.row_f32(r, out), dx);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{arbitrary_codebook_bytes, Codebook};
    use crate::storage::ByteStorage;
    use crate::testing::randn_vec;

    /// Every kernel gives the product of the dequantised operands, for
    /// several matrices and numbers of tokens at once.
    #[test]
    fn products_match_the_dequantised_operands() {
        let (rows, cols) = (24, 512);
        let matrices: Vec<Arc<CodebookMatrix>> = Codebook::ALL
            .into_iter()
            .map(|c| {
                let bytes = arbitrary_codebook_bytes(c, rows * cols / CODEBOOK_BLOCK);
                Arc::new(CodebookMatrix::from_storage(ByteStorage::owned(bytes), c, rows, cols).unwrap())
            })
            .collect();
        let inputs: Vec<QuantizedRows> =
            (1..=4).map(|t| QuantizedRows::quantize_with(&randn_vec(t * cols, t as u64), cols, ACTIVATIONS)).collect();
        let pairs: Vec<_> = inputs.iter().zip(&matrices).collect();
        for isa in Isa::available() {
            for ((x, w), y) in pairs.iter().zip(matmul_grouped_with(isa, &pairs)) {
                let mut row = vec![0.0; cols];
                for (i, got) in y.into_iter().enumerate() {
                    let (t, j) = (i / rows, i % rows);
                    w.row_f32(j, &mut row);
                    let terms = || {
                        row.iter().zip(x.row(t)).enumerate().map(|(i, (&w, &q))| f64::from(w * f32::from(q) * x.scale(t, i / PLANAR_BLOCK)))
                    };
                    let (want, size) = (terms().sum::<f64>(), terms().map(f64::abs).sum::<f64>());
                    assert!((f64::from(got) - want).abs() < 1e-6 * size, "{isa:?} {:?} ({t}, {j}): {got} vs {want}", w.codebook());
                }
            }
        }
    }
}

//! Products with [`CodebookMatrix`] weights: the activations are quantised to
//! int8 with one scale per 128 values, every superblock is unpacked once into
//! the first-level cache and reduced with integer arithmetic for all tokens.
//! With AVX2, those of up to four tokens never leave the registers.

#[cfg(target_arch = "x86_64")]
mod avx2;

use std::sync::Arc;

use super::par::grouped_outputs;
use super::ternary::{isa, Isa, QuantizedRows};
use crate::dtype::Half;
use crate::quant::{ActQuant, CodebookMatrix, Levels, Scales, Unpack, CODEBOOK_BLOCK, FACTOR_GROUP, GROUPS, PLANAR_BLOCK};

/// Activation scales per superblock.
const ACT_SCALES: usize = CODEBOOK_BLOCK / PLANAR_BLOCK;
/// Sums of activations per superblock.
const SUMS: usize = CODEBOOK_BLOCK / FACTOR_GROUP;
/// How [`QuantizedRows`] are quantised for these products.
pub const ACTIVATIONS: ActQuant = ActQuant::Block;

/// Whether the products run in vectors on this CPU.
pub fn vectorised() -> bool {
    isa() != Isa::Scalar
}

/// `[tokens, rows]` outputs of several `(activations, matrix)` pairs, each
/// with its own tokens, in one parallel pass.
pub fn matmul_grouped(pairs: &[(&QuantizedRows, &Arc<CodebookMatrix>)]) -> Vec<Vec<f32>> {
    matmul_grouped_with(isa(), pairs)
}

fn matmul_grouped_with(isa: Isa, pairs: &[(&QuantizedRows, &Arc<CodebookMatrix>)]) -> Vec<Vec<f32>> {
    assert!(pairs.iter().all(|(x, w)| x.width == w.cols()), "activation width mismatch");
    let inputs: Vec<Input> = pairs.iter().map(|&(x, w)| Input::new(x, w)).collect();
    let shapes: Vec<_> = pairs.iter().map(|(x, w)| (w.rows(), w.cols(), x.tokens())).collect();
    grouped_outputs(&shapes, |p, first, out| {
        row_outputs(isa, &inputs[p], pairs[p].1, first, out);
    })
}

/// Activations and what the products with the offsets and centers of the
/// weights take.
struct Input<'a> {
    rows: &'a QuantizedRows,
    /// The sum of every 16 activations, for linear weights.
    sums: Vec<i16>,
}

/// The activations of a token for one superblock.
#[derive(Clone, Copy)]
struct InputBlock<'a> {
    x: &'a [i8; CODEBOOK_BLOCK],
    scales: &'a [f32; ACT_SCALES],
    sums: &'a [i16; SUMS],
}

impl<'a> Input<'a> {
    fn new(rows: &'a QuantizedRows, w: &CodebookMatrix) -> Self {
        let tokens = if w.codebook().is_linear() { rows.tokens() } else { 0 };
        let sum = |group: &[i8; FACTOR_GROUP]| group.iter().map(|&x| i16::from(x)).sum();
        Self { rows, sums: (0..tokens).flat_map(|t| rows.padded_row(t).as_chunks().0).map(sum).collect() }
    }

    #[inline(always)]
    fn token(&self, t: usize) -> InputToken<'_> {
        let sums = self.sums.as_chunks().0.get(t * (self.rows.width / CODEBOOK_BLOCK)..).unwrap_or(&[]);
        InputToken { x: self.rows.padded_row(t).as_chunks().0, scales: self.rows.scales_of(t).as_chunks().0, sums }
    }
}

/// The parts of an [`InputBlock`] for every superblock.
struct InputToken<'a> {
    x: &'a [[i8; CODEBOOK_BLOCK]],
    scales: &'a [[f32; ACT_SCALES]],
    sums: &'a [[i16; SUMS]],
}

impl<'a> InputToken<'a> {
    #[inline(always)]
    fn block(&self, b: usize) -> InputBlock<'a> {
        InputBlock { x: &self.x[b], scales: &self.scales[b], sums: self.sums.get(b).unwrap_or(&[0; SUMS]) }
    }
}

/// The outputs from `first` on, those of every token together.
fn row_outputs(isa: Isa, x: &Input<'_>, w: &CodebookMatrix, first: usize, out: &mut [f32]) {
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 | Isa::AvxVnni | Isa::Avx512Vnni => {
            assert!(isa.supported());
            // SAFETY: each of these instruction sets includes AVX2 and FMA.
            unsafe { avx2::rows(x, w, first, out) }
        }
        _ => {
            for (i, col) in out.chunks_exact_mut(x.rows.tokens()).enumerate() {
                row_with(x, w, first + i, col, Levels::ZERO, dot_scalar);
            }
        }
    }
}

/// The products of a row by way of `levels`, which a superblock is unpacked
/// to once for all tokens; `dot` reduces them with the activations.
#[inline(always)]
fn row_with<L: Unpack>(
    x: &Input<'_>,
    w: &CodebookMatrix,
    j: usize,
    col: &mut [f32],
    mut levels: L,
    dot: impl Fn(&L, Scales, InputBlock<'_>) -> f32,
) {
    col.fill(0.0);
    let codebook = w.codebook();
    for (b, block) in w.row(j).chunks_exact(codebook.block_bytes()).enumerate() {
        let scales = codebook.decode(block, &mut levels);
        for (t, y) in col.iter_mut().enumerate() {
            *y += dot(&levels, scales, x.token(t).block(b));
        }
    }
    col.iter_mut().for_each(|y| *y *= codebook.unit());
}

/// `Σ scale · Σ (factor · level - offset) · x` over a superblock, in
/// [`Codebook::unit`](crate::quant::Codebook::unit)s.
#[inline(always)]
fn dot_scalar(w: &Levels, scales: Scales, x: InputBlock<'_>) -> f32 {
    const PER_SCALE: usize = PLANAR_BLOCK / FACTOR_GROUP;
    let groups = w.levels.as_chunks::<{ FACTOR_GROUP / 8 }>().0.iter().zip(x.x.as_chunks::<FACTOR_GROUP>().0);
    let (mut sums, mut offsets) = ([0i32; ACT_SCALES], [0i32; ACT_SCALES]);
    for (g, ((w8, x8), &factor)) in groups.zip(&w.factors).enumerate() {
        let w8 = w8.iter().flat_map(|word| word.to_le_bytes());
        let sum: i32 = w8.zip(x8).map(|(w, &x)| i32::from(i16::from(w as i8) * i16::from(x))).sum();
        sums[g / PER_SCALE] += sum * i32::from(factor);
    }
    for (g, (&offset, &sum)) in w.offsets.iter().zip(x.sums.as_chunks::<2>().0).enumerate() {
        offsets[g / (GROUPS / ACT_SCALES)] += i32::from(offset) * sum.iter().map(|&s| i32::from(s)).sum::<i32>();
    }
    let (level, offset) = (Half::F16.decode(scales.levels), Half::F16.decode(scales.offsets));
    sums.iter().zip(&offsets).zip(x.scales).map(|((&s, &o), scale)| (s as f32 * level - o as f32 * offset) * scale).sum()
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
            (1..=5).map(|t| QuantizedRows::quantize_with(&randn_vec(t * cols, t as u64), cols, ACTIVATIONS)).collect();
        let pairs: Vec<_> = matrices.iter().flat_map(|w| inputs.iter().map(move |x| (x, w))).collect();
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

    /// The products of a token do not depend on the tokens beside it, bit
    /// for bit: guesses are checked together and must not change the reply.
    #[test]
    fn products_do_not_depend_on_the_number_of_tokens() {
        let (rows, cols, tokens) = (8, 512, 70);
        let x = randn_vec(tokens * cols, 7);
        let quantised = |x: &[f32]| QuantizedRows::quantize_with(x, cols, ACTIVATIONS);
        for codebook in Codebook::ALL {
            let bytes = arbitrary_codebook_bytes(codebook, rows * cols / CODEBOOK_BLOCK);
            let w = Arc::new(CodebookMatrix::from_storage(ByteStorage::owned(bytes), codebook, rows, cols).unwrap());
            for isa in Isa::available() {
                let single: Vec<Vec<f32>> = x.chunks(cols).map(|x| matmul_grouped_with(isa, &[(&quantised(x), &w)]).remove(0)).collect();
                for n in [2, 3, 4, 5, tokens] {
                    let together = matmul_grouped_with(isa, &[(&quantised(&x[..n * cols]), &w)]).remove(0);
                    assert!(together == single[..n].concat(), "{isa:?} {codebook:?}, {n} tokens");
                }
            }
        }
    }
}

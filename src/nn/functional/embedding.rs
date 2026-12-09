//! Embedding lookups: trainable tables and frozen (quantised) ones.

use crate::kernels::vector::add_assign;
use crate::quant::{HalfMatrix, PackedTernary, Q8Matrix};
use crate::tensor::{Backward, Ctx, Tensor};

struct EmbeddingBackward {
    ids: Vec<u32>,
}

impl Backward for EmbeddingBackward {
    fn name(&self) -> &'static str {
        "EmbeddingBackward"
    }

    fn backward(&self, ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let w = ctx.input(0);
        let h = w.size(1);
        let mut dw = vec![0.0; w.numel()];
        for (&id, g) in self.ids.iter().zip(grad.chunks(h)) {
            add_assign(&mut dw[id as usize * h..(id as usize + 1) * h], g);
        }
        vec![Some(dw)]
    }
}

/// Look up rows of `weight: [V, H]`; the result has shape `[*dims, H]`.
pub fn embedding(weight: &Tensor, ids: &[u32], dims: &[usize]) -> Tensor {
    let (vocab, h) = (weight.size(0), weight.size(1));
    let (out, shape) = {
        let wd = weight.data();
        gather_rows(ids, dims, vocab, h, |id, row| row.copy_from_slice(&wd[id * h..(id + 1) * h]))
    };
    Tensor::from_op(out, shape, EmbeddingBackward { ids: ids.to_vec() }, vec![weight.clone()])
}

/// Rows `ids` of a `[vocab, h]` table filled by `fill(id, row)`, shaped `[*dims, h]`.
fn gather_rows(ids: &[u32], dims: &[usize], vocab: usize, h: usize, mut fill: impl FnMut(usize, &mut [f32])) -> (Vec<f32>, Vec<usize>) {
    assert_eq!(ids.len(), dims.iter().product::<usize>(), "embedding: ids do not match dims");
    let mut out = vec![0.0; ids.len() * h];
    for (row, &id) in out.chunks_mut(h).zip(ids) {
        assert!((id as usize) < vocab, "token id {id} out of range for vocabulary of {vocab}");
        fill(id as usize, row);
    }
    let mut shape = dims.to_vec();
    shape.push(h);
    (out, shape)
}

/// Look up rows of a frozen 8-bit table (no gradient).
pub fn q8_embedding(weight: &Q8Matrix, ids: &[u32], dims: &[usize]) -> Tensor {
    let (vocab, h) = weight.shape();
    let (out, shape) = gather_rows(ids, dims, vocab, h, |id, row| weight.row_f32(id, row));
    Tensor::from_vec(out, shape)
}

/// Look up rows of a frozen 16-bit table (no gradient).
pub fn half_embedding(weight: &HalfMatrix, ids: &[u32], dims: &[usize]) -> Tensor {
    let (vocab, h) = weight.shape();
    let (out, shape) = gather_rows(ids, dims, vocab, h, |id, row| weight.row_f32(id, row));
    Tensor::from_vec(out, shape)
}

/// Look up rows of a frozen packed ternary table (no gradient).
pub fn packed_embedding(weight: &PackedTernary, ids: &[u32], dims: &[usize]) -> Tensor {
    let (vocab, h) = weight.shape();
    let mut levels = vec![0i8; h];
    let (out, shape) = gather_rows(ids, dims, vocab, h, |id, row| weight.dequantize_row(id, &mut levels, row));
    Tensor::from_vec(out, shape)
}

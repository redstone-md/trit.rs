//! The joint key and value up-projection of an MLA layer, applied per head.

use std::ops::Range;

use crate::kernels::vector::{axpy, dot};
use crate::kernels::{half, q8};
use crate::nn::Matrix;

/// `[heads · (nope + v), kv_lora]` weights: for every head the rows that make
/// its keys from a latent, then those that make its values. In place of the
/// projection, attention takes single heads of it, from either side.
pub(super) struct LatentMap {
    pub weight: Matrix,
    /// Rows of a head that make keys.
    pub nope: usize,
    /// Rows of a head that make values.
    pub values: usize,
}

impl LatentMap {
    fn rows(&self, head: usize) -> (Range<usize>, Range<usize>) {
        let first = head * (self.nope + self.values);
        (first..first + self.nope, first + self.nope..first + self.nope + self.values)
    }

    /// `out += W_k[head]ᵀ · q`: the query of a head on latents.
    pub fn absorb(&self, head: usize, q: &[f32], out: &mut [f32]) {
        let rows = self.rows(head).0.zip(q);
        match &self.weight {
            Matrix::Tensor(t) => {
                let w = t.data();
                rows.for_each(|(r, &q)| axpy(q, &w[r * out.len()..][..out.len()], out))
            }
            Matrix::Half(h) => rows.for_each(|(r, &q)| half::axpy(h.half(), q, h.row(r), out)),
            Matrix::Q8(m) => rows.for_each(|(r, &q)| q8::axpy(q, m.row(r), m.row_scales(r), out)),
            Matrix::Packed(_) => unreachable!("the layer keeps no packed weights"),
        }
    }

    /// `out = W_v[head] · latent`: the values of a head.
    pub fn expand(&self, head: usize, latent: &[f32], out: &mut [f32]) {
        let rows = out.iter_mut().zip(self.rows(head).1);
        match &self.weight {
            Matrix::Tensor(t) => {
                let w = t.data();
                rows.for_each(|(o, r)| *o = dot(latent, &w[r * latent.len()..][..latent.len()]))
            }
            Matrix::Half(h) => rows.for_each(|(o, r)| *o = half::dot(h.half(), latent, h.row(r))),
            Matrix::Q8(m) => rows.for_each(|(o, r)| *o = q8::dot(latent, m.row(r), m.row_scales(r))),
            Matrix::Packed(_) => unreachable!("the layer keeps no packed weights"),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::dtype::DType;
    use crate::quant::{HalfMatrix, Q8Matrix};
    use crate::storage::ByteStorage;
    use crate::tensor::Tensor;
    use crate::testing::{assert_close, randn_vec};

    /// Every kind of weights gives the products of the `f32` ones, up to its precision.
    #[test]
    fn all_weights_agree() {
        let (heads, nope, values, lora) = (3, 5, 4, 70);
        let rows = heads * (nope + values);
        let w = randn_vec(rows * lora, 1);
        let f16: Vec<u8> = w.iter().flat_map(|&x| crate::dtype::Half::F16.encode(x).to_le_bytes()).collect();
        let maps = [
            Matrix::Tensor(Tensor::from_vec(w.clone(), [rows, lora])),
            Matrix::Half(Arc::new(HalfMatrix::from_storage(ByteStorage::owned(f16), rows, lora, DType::F16).unwrap())),
            Matrix::Q8(Arc::new(Q8Matrix::quantize(&w, rows, lora).unwrap())),
        ]
        .map(|weight| LatentMap { weight, nope, values });
        let (q, latent) = (randn_vec(nope, 2), randn_vec(lora, 3));
        for head in 0..heads {
            let (keys, vals) = maps[0].rows(head);
            let absorbed: Vec<f32> = (0..lora).map(|c| keys.clone().zip(&q).map(|(r, q)| w[r * lora + c] * q).sum()).collect();
            let expanded: Vec<f32> = vals.map(|r| (0..lora).map(|c| w[r * lora + c] * latent[c]).sum()).collect();
            for map in &maps {
                let (mut a, mut e) = (vec![0.0; lora], vec![0.0; values]);
                map.absorb(head, &q, &mut a);
                map.expand(head, &latent, &mut e);
                assert_close(&a, &absorbed, 0.1);
                assert_close(&e, &expanded, 0.3);
            }
        }
    }
}

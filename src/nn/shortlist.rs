//! The largest outputs of a wide frozen projection without all of its
//! products: a ternary sketch of the weights, several times smaller, ranks
//! the outputs, and only the best ranked are computed with the weights
//! themselves. Good enough to guess tokens with a vocabulary head, whose
//! other outputs are then never looked at; not a replacement of it.

use std::sync::Arc;

use super::{DenseWeight, FrozenLinear};
use crate::kernels::{pool, ternary};
use crate::quant::{ActQuant, PackedTernary, TernaryLayout};
use crate::tensor::Tensor;
use crate::Result;

/// Outputs ranked by one parallel task.
const RANKED: usize = 1 << 13;

/// See the module documentation.
pub struct Shortlist {
    sketch: Arc<PackedTernary>,
    exact: Box<dyn SomeOutputs>,
    keep: usize,
}

/// A projection of which single outputs can be computed.
trait SomeOutputs: Send + Sync {
    /// Outputs `rows` for one input, as the whole projection gives them.
    fn outputs(&self, x: &Tensor, rows: &[u32]) -> Vec<f32>;
}

impl<W: DenseWeight> SomeOutputs for FrozenLinear<W> {
    fn outputs(&self, x: &Tensor, rows: &[u32]) -> Vec<f32> {
        W::linear(x, &Arc::new(self.weight().take_rows(rows))).to_vec()
    }
}

impl Shortlist {
    /// Of the outputs of `weight`, the `keep` ranked best.
    pub(super) fn new<W: DenseWeight>(weight: &Arc<W>, keep: usize) -> Result<Self> {
        let (rows, cols) = (weight.out_features(), weight.in_features());
        let sketch = PackedTernary::quantize_grouped_rows(rows, cols, TernaryLayout::COMPUTE, |r, out| weight.row_f32(r, out))?;
        Ok(Self { sketch: Arc::new(sketch), exact: Box::new(FrozenLinear::new(weight.clone())), keep })
    }

    /// Outputs for the input `x: [1, 1, in]`: minus infinity but for those
    /// ranked best, which are exact.
    pub fn outputs(&self, x: &Tensor) -> Vec<f32> {
        let input = ternary::QuantizedRows::quantize_with(&x.data(), self.sketch.cols(), ActQuant::Block);
        let ranks = ternary::matmul_i8_routed(&[(&input, &self.sketch)]).remove(0);
        let best = largest(&ranks, self.keep);
        let mut out = vec![f32::NEG_INFINITY; ranks.len()];
        for (&i, y) in best.iter().zip(self.exact.outputs(x, &best)) {
            out[i as usize] = y;
        }
        out
    }
}

/// The indices of the `n` largest `values`, in no particular order; of equal
/// values, those that come first.
fn largest(values: &[f32], n: usize) -> Vec<u32> {
    let cut = |order: &mut Vec<u32>| {
        if n < order.len() {
            let rank = |i: &u32| values[*i as usize];
            order.select_nth_unstable_by(n, |a, b| rank(b).total_cmp(&rank(a)).then(a.cmp(b)));
            order.truncate(n);
        }
    };
    let mut parts: Vec<Vec<u32>> = vec![Vec::new(); values.len().div_ceil(RANKED)];
    pool::for_each_chunk(&mut parts, 1, |k, part| {
        part[0].extend((k * RANKED) as u32..((k + 1) * RANKED).min(values.len()) as u32);
        cut(&mut part[0]);
    });
    let mut best = parts.concat();
    cut(&mut best);
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::{Forward, Projection, Q8Linear};
    use crate::quant::Q8Matrix;
    use crate::testing::randn_vec;

    #[test]
    fn the_largest_come_first_of_equals() {
        let n = 3 * RANKED + 5;
        let values: Vec<f32> = (0..n).map(|i| ((i * 7919) % 1000) as f32).collect();
        let mut want: Vec<u32> = (0..n as u32).collect();
        want.sort_by(|&a, &b| values[b as usize].total_cmp(&values[a as usize]).then(a.cmp(&b)));
        for k in [1, 40, n - 1, n, n + 1] {
            let mut got = largest(&values, k);
            got.sort_by(|&a, &b| values[b as usize].total_cmp(&values[a as usize]).then(a.cmp(&b)));
            assert_eq!(got, want[..k.min(n)], "{k}");
        }
    }

    /// Inputs that point towards one row, as hidden states towards the token
    /// they predict, find it, with the output of the whole projection.
    #[test]
    fn shortlisted_outputs_are_those_of_the_projection() {
        let (rows, cols, keep) = (4096, 256, 32);
        let weights = randn_vec(rows * cols, 3);
        let whole = Q8Linear::new(Arc::new(Q8Matrix::quantize(&weights, rows, cols).unwrap()));
        let shortlist = whole.shortlist(keep).unwrap().unwrap();
        for (k, row) in [0, 17, 4095].into_iter().enumerate() {
            let noise = randn_vec(cols, 50 + k as u64);
            let x: Vec<f32> = noise.iter().zip(&weights[row * cols..]).map(|(n, w)| n + 0.5 * w).collect();
            let x = Tensor::from_vec(x, [1, 1, cols]);
            let (all, some) = (whole.forward(&x).to_vec(), shortlist.outputs(&x));
            let kept: Vec<usize> = (0..rows).filter(|&i| some[i] > f32::NEG_INFINITY).collect();
            assert_eq!(kept.len(), keep);
            assert!(kept.iter().all(|&i| some[i] == all[i]));
            let best = |y: &[f32]| (0..rows).max_by(|&a, &b| y[a].total_cmp(&y[b])).unwrap();
            assert_eq!((best(&some), best(&all)), (row, row));
        }
        // Not worth it where few outputs would be left out.
        assert!(whole.shortlist(rows / 4).is_none());
    }
}

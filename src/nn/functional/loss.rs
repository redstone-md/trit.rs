//! Loss functions.

use rayon::prelude::*;

use super::rows_of;
use crate::kernels::softmax::log_sum_exp;
use crate::tensor::{Backward, Ctx, Tensor};

struct CrossEntropyBackward {
    targets: Vec<u32>,
    ignore_index: Option<u32>,
    count: usize,
}

impl Backward for CrossEntropyBackward {
    fn name(&self) -> &'static str {
        "CrossEntropyBackward"
    }

    fn backward(&self, ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let logits = ctx.input(0).data();
        let c = ctx.input(0).shape().last();
        let scale = grad[0] / self.count.max(1) as f32;
        let mut dx = crate::tensor::softmax_rows(&logits, c, false);
        dx.par_chunks_mut(c).zip(self.targets.par_iter()).for_each(|(row, &t)| {
            if Some(t) == self.ignore_index {
                row.fill(0.0);
            } else {
                row[t as usize] -= 1.0;
                row.iter_mut().for_each(|v| *v *= scale);
            }
        });
        vec![Some(dx)]
    }
}

/// Mean cross-entropy of `logits: [..., C]` against class indices.
pub fn cross_entropy(logits: &Tensor, targets: &[u32], ignore_index: Option<u32>) -> Tensor {
    let (rows, c) = rows_of(logits);
    assert_eq!(rows, targets.len(), "cross_entropy: {} rows vs {} targets", rows, targets.len());
    let (sum, count) = logits
        .data()
        .par_chunks(c)
        .zip(targets.par_iter())
        .filter(|(_, t)| Some(**t) != ignore_index)
        .map(|(row, &t)| {
            assert!((t as usize) < c, "target {t} out of range for {c} classes");
            ((log_sum_exp(row) - row[t as usize]) as f64, 1usize)
        })
        .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    let loss = if count == 0 { 0.0 } else { (sum / count as f64) as f32 };
    let op = CrossEntropyBackward { targets: targets.to_vec(), ignore_index, count };
    Tensor::from_op(vec![loss], (), op, vec![logits.clone()])
}

/// Mean squared error.
pub fn mse_loss(input: &Tensor, target: &Tensor) -> Tensor {
    input.sub(target).square().mean()
}

/// Binary cross-entropy on probabilities.
pub fn binary_cross_entropy(prob: &Tensor, target: &Tensor) -> Tensor {
    let p = prob.clamp(1e-7, 1.0 - 1e-7);
    let pos = target.mul(&p.log());
    let neg = (1.0 - target).mul(&(1.0 - &p).log());
    pos.add(&neg).mean().neg()
}

//! Low-rank updates `y += scale · (x Aᵀ) Bᵀ` of LoRA adapters at inference.
//!
//! In batch-1 decoding both products are too small for the matrix kernels to
//! split across threads (`[1, in] × [r, in]ᵀ` and `[1, r] × [out, r]ᵀ` for a
//! rank `r` of 8 or 16), so they would stream the adapter matrices through a
//! single core. Here every output element is its own unit of work, spread
//! over the spinning [`pool`] in tasks of a few thousand multiply-accumulates,
//! and the updates of sibling projections (which share their input) run in
//! the same two parallel loops.

use std::cell::RefCell;
use std::sync::{Mutex, PoisonError};

use super::{half, pool, vector};
use crate::dtype::HALF_BYTES;
use crate::quant::HalfMatrix;

/// Multiply-accumulates a parallel task aims for.
const TASK_MACS: usize = 1 << 14;

thread_local! {
    /// Rows of 16-bit factors widened by a task, kept for the next task (a
    /// few tens of KiB at most: about [`TASK_MACS`] values).
    static SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// The rows of one factor of a low-rank update.
#[derive(Clone, Copy)]
pub enum Rows<'a> {
    /// Row-major `f32` values.
    F32(&'a [f32]),
    /// Frozen 16-bit storage, read at half the size.
    Half(&'a HalfMatrix),
}

impl<'a> Rows<'a> {
    fn len(self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::Half(h) => h.numel(),
        }
    }

    /// Whether stored rows are `cols` long (`f32` rows are as long as asked).
    fn fits(self, cols: usize) -> bool {
        !matches!(self, Self::Half(h) if h.cols() != cols)
    }

    /// Rows `start..start + n`, each `cols` long, as `f32`: borrowed, or
    /// widened exactly from 16-bit storage into `scratch` in one go (the rows
    /// lie back to back), so either way the same numbers are summed alike.
    #[inline]
    fn block<'s>(self, start: usize, n: usize, cols: usize, scratch: &'s mut Vec<f32>) -> &'s [f32]
    where
        'a: 's,
    {
        let range = start * cols..(start + n) * cols;
        match self {
            Self::F32(v) => &v[range],
            Self::Half(h) => {
                if scratch.len() < range.len() {
                    scratch.resize(range.len(), 0.0);
                }
                let out = &mut scratch[..range.len()];
                half::widen_exact(h.half(), &h.storage()[range.start * HALF_BYTES..range.end * HALF_BYTES], out);
                out
            }
        }
    }
}

/// The factors `a: [r, in]` and `b: [out, r]` and the scale of one low-rank
/// update `y += scale · (x Aᵀ) Bᵀ`.
#[derive(Clone, Copy)]
pub struct Update<'a> {
    /// The down-projection `A`.
    pub a: Rows<'a>,
    /// The up-projection `B`.
    pub b: Rows<'a>,
    /// The factor applied to the product (`alpha / r` for LoRA).
    pub scale: f32,
}

impl Update<'_> {
    /// The rank of the update, mapping `inp` inputs to `out` outputs.
    fn rank(&self, inp: usize, out: usize) -> usize {
        let rank = self.a.len() / inp.max(1);
        let consistent = self.a.len() == rank * inp && self.b.len() == out * rank && self.a.fits(inp) && self.b.fits(rank);
        assert!(consistent, "low-rank update: inconsistent shapes");
        rank
    }
}

/// `y += scale · (x Aᵀ) Bᵀ` for each `(update, y)` of `updates`, all of
/// the input `x: [tokens, in]` (each `y: [tokens, out]` of its own width),
/// in two parallel loops in all. Every element is computed as
/// [`gemm::matmul_nt`] computes the two products (of the widened values, for
/// 16-bit factors) and added as `y + low · scale`, so the results equal those
/// of the separate products bit for bit.
///
/// [`gemm::matmul_nt`]: super::gemm::matmul_nt
pub fn add_low_rank(x: &[f32], tokens: usize, updates: &mut [(Update<'_>, &mut [f32])]) {
    if tokens == 0 {
        return;
    }
    let inp = x.len() / tokens;
    assert_eq!(x.len(), tokens * inp, "low-rank update: inconsistent shapes");
    // Each update with its rank and output width.
    let shapes: Vec<(Update<'_>, usize, usize)> = updates
        .iter()
        .map(|(u, y)| {
            let out = y.len() / tokens;
            (*u, u.rank(inp, out), out)
        })
        .collect();
    let mut lows: Vec<Vec<f32>> = shapes.iter().map(|&(_, rank, _)| vec![0.0; tokens * rank]).collect();
    for_each_block(lows.iter_mut().map(|low| (low.as_mut_slice(), inp)), |u, start, block, scratch| {
        let (update, rank, _) = shapes[u];
        for (i, v) in (start..).zip(block) {
            let (t, r) = (i / rank, i % rank);
            *v = vector::dot(&x[t * inp..(t + 1) * inp], update.a.block(r, 1, inp, scratch));
        }
    });
    let outputs = updates.iter_mut().zip(&shapes).map(|((_, y), &(_, rank, _))| (&mut **y, rank));
    for_each_block(outputs, |u, start, mut block, scratch| {
        let (update, rank, out) = shapes[u];
        let mut i = start;
        // Runs of the outputs of one token, whose rows of `b` lie together.
        while !block.is_empty() {
            let (t, j) = (i / out, i % out);
            let (run, rest) = block.split_at_mut((out - j).min(block.len()));
            let low = &lows[u][t * rank..(t + 1) * rank];
            let b = update.b.block(j, run.len(), rank, scratch);
            for (v, row) in run.iter_mut().zip(b.chunks_exact(rank.max(1))) {
                *v += vector::dot(low, row) * update.scale;
            }
            i += run.len();
            block = rest;
        }
    });
}

/// `f(n, start, block, scratch)` for consecutive blocks of the elements of
/// the `n`-th `(buffer, macs)` of `outs` (`block` starting at element
/// `start`), each element worth `macs` multiply-accumulates, for all `n` in
/// one parallel loop of tasks of about [`TASK_MACS`], each lent the
/// [`SCRATCH`] buffer of its thread.
fn for_each_block<'a>(outs: impl Iterator<Item = (&'a mut [f32], usize)>, f: impl Fn(usize, usize, &mut [f32], &mut Vec<f32>) + Sync) {
    let tasks: Vec<Mutex<(usize, usize, &mut [f32])>> = outs
        .enumerate()
        .flat_map(|(n, (out, macs))| {
            let chunk = TASK_MACS.div_ceil(macs.max(1));
            out.chunks_mut(chunk).enumerate().map(move |(k, block)| Mutex::new((n, k * chunk, block)))
        })
        .collect();
    pool::run(tasks.len(), |k| {
        let mut task = tasks[k].lock().unwrap_or_else(PoisonError::into_inner);
        let (n, start, block) = &mut *task;
        SCRATCH.with_borrow_mut(|scratch| f(*n, *start, block, scratch));
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DType;
    use crate::kernels::gemm::matmul_nt;

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn matches_the_separate_products_bit_for_bit() {
        crate::rng::manual_seed(11);
        let randn = |n: usize| crate::tensor::Tensor::randn([n]).to_vec();
        for (tokens, inp, rank, out) in [(1, 2048, 16, 6144), (1, 6144, 16, 2048), (3, 70, 5, 33), (9, 512, 8, 1024)] {
            let (x, a, b, y0) = (randn(tokens * inp), randn(rank * inp), randn(out * rank), randn(tokens * out));
            let scale = 0.37;
            let check = |update: Update<'_>, delta: &[f32], what: &str| {
                let want: Vec<u32> = y0.iter().zip(delta).map(|(y, d)| (y + d * scale).to_bits()).collect();
                let mut y = y0.clone();
                add_low_rank(&x, tokens, &mut [(update, &mut y)]);
                assert_eq!(bits(&y), want, "{what} factors, {tokens}×{inp}, rank {rank}, out {out}");
            };
            // `scale · (x Aᵀ) Bᵀ` from two separate products.
            let separate = |a: &[f32], b: &[f32]| {
                let (mut low, mut delta) = (vec![0.0; tokens * rank], vec![0.0; tokens * out]);
                matmul_nt(&x, a, &mut low, tokens, inp, rank, false);
                matmul_nt(&low, b, &mut delta, tokens, rank, out, false);
                delta
            };
            check(Update { a: Rows::F32(&a), b: Rows::F32(&b), scale }, &separate(&a, &b), "f32");

            let half = |v: &[f32], rows, cols| HalfMatrix::from_f32(v, rows, cols, DType::F16).unwrap();
            let (a, b) = (half(&a, rank, inp), half(&b, out, rank));
            let delta = separate(&a.to_f32(), &b.to_f32());
            check(Update { a: Rows::Half(&a), b: Rows::Half(&b), scale }, &delta, "16-bit");
        }
    }

    #[test]
    fn grouped_updates_equal_separate_ones() {
        crate::rng::manual_seed(12);
        let randn = |n: usize| crate::tensor::Tensor::randn([n]).to_vec();
        let (tokens, inp) = (3, 96);
        let shapes = [(8, 40), (4, 7), (8, 130)];
        let factors: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> =
            shapes.iter().map(|&(rank, out)| (randn(rank * inp), randn(out * rank), randn(tokens * out))).collect();
        let x = randn(tokens * inp);
        fn update((a, b, _): &(Vec<f32>, Vec<f32>, Vec<f32>), i: usize) -> Update<'_> {
            Update { a: Rows::F32(a), b: Rows::F32(b), scale: 0.5 + i as f32 }
        }
        let mut grouped: Vec<Vec<f32>> = factors.iter().map(|f| f.2.clone()).collect();
        let mut group: Vec<_> =
            factors.iter().enumerate().zip(grouped.iter_mut()).map(|((i, f), y)| (update(f, i), y.as_mut_slice())).collect();
        add_low_rank(&x, tokens, &mut group);
        for (i, (f, y)) in factors.iter().zip(&grouped).enumerate() {
            let mut alone = f.2.clone();
            add_low_rank(&x, tokens, &mut [(update(f, i), &mut alone)]);
            assert_eq!(bits(y), bits(&alone), "update {i}");
        }
    }
}

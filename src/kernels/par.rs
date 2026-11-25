//! Size-gated rayon helpers shared by element-wise code paths.

use rayon::prelude::*;

/// Element count above which element-wise loops run in parallel.
pub const PAR_ELEMS: usize = 1 << 15;
/// Elements per parallel task in reductions.
const SUM_CHUNK: usize = 4096;

/// `src.map(f)`, in parallel for large inputs.
pub fn par_map(src: &[f32], f: impl Fn(f32) -> f32 + Sync) -> Vec<f32> {
    if src.len() >= PAR_ELEMS {
        src.par_iter().map(|&x| f(x)).collect()
    } else {
        src.iter().map(|&x| f(x)).collect()
    }
}

/// `zip(a, b).map(f)`, in parallel for large inputs.
pub fn par_zip_map(a: &[f32], b: &[f32], f: impl Fn(f32, f32) -> f32 + Sync) -> Vec<f32> {
    if a.len() >= PAR_ELEMS {
        a.par_iter().zip(b.par_iter()).map(|(&x, &y)| f(x, y)).collect()
    } else {
        a.iter().zip(b).map(|(&x, &y)| f(x, y)).collect()
    }
}

/// `Σ f(x)`, in parallel for large inputs.
pub fn par_sum_by(src: &[f32], f: impl Fn(f32) -> f32 + Sync) -> f32 {
    if src.len() >= PAR_ELEMS {
        src.par_chunks(SUM_CHUNK).map(|c| c.iter().map(|&x| f(x)).sum::<f32>()).sum()
    } else {
        src.iter().map(|&x| f(x)).sum()
    }
}

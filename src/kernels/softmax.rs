//! Numerically stable softmax primitives over a single row.

/// Largest element (`-inf` for an empty row).
#[inline]
pub fn row_max(x: &[f32]) -> f32 {
    // In lanes, which the compiler vectorises.
    let mut lanes = [f32::NEG_INFINITY; 16];
    let chunks = x.chunks_exact(lanes.len());
    let rest = chunks.remainder();
    for chunk in chunks {
        lanes.iter_mut().zip(chunk).for_each(|(m, &v)| *m = m.max(v));
    }
    lanes.iter().chain(rest).copied().fold(f32::NEG_INFINITY, f32::max)
}

/// Largest absolute value (0 for an empty row).
#[inline(always)]
pub fn abs_max(x: &[f32]) -> f32 {
    // In lanes, which vectorise, and indexed for the callers compiled for
    // wider vectors, into which closures are not inlined.
    let (chunks, rest) = x.as_chunks::<8>();
    let mut lanes = [0.0f32; 8];
    for chunk in chunks {
        for i in 0..8 {
            lanes[i] = lanes[i].max(chunk[i].abs());
        }
    }
    lanes.iter().chain(rest).fold(0.0, |m, v| m.max(v.abs()))
}

/// `log Σ exp(x)`.
#[inline]
pub fn log_sum_exp(x: &[f32]) -> f32 {
    let m = row_max(x);
    m + x.iter().map(|v| (v - m).exp()).sum::<f32>().ln()
}

/// Replace `x` by `softmax(x)`.
#[inline]
pub fn softmax_inplace(x: &mut [f32]) {
    let max = row_max(x);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    x.iter_mut().for_each(|v| *v *= inv);
}

/// Replace `x` by `log_softmax(x)`.
#[inline]
pub fn log_softmax_inplace(x: &mut [f32]) {
    let lse = log_sum_exp(x);
    x.iter_mut().for_each(|v| *v -= lse);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_and_lse_agree() {
        let x = [1.0f32, 2.0, 3.0];
        let mut p = x;
        softmax_inplace(&mut p);
        let mut l = x;
        log_softmax_inplace(&mut l);
        for i in 0..3 {
            assert!((p[i].ln() - l[i]).abs() < 1e-6);
        }
        assert!((log_sum_exp(&x) - 3.407_606).abs() < 1e-5);
        assert_eq!(abs_max(&[-4.0, 2.0]), 4.0);
        // The largest is found wherever it is, NaNs aside.
        for (n, at) in (1..40).flat_map(|n| (0..n).map(move |at| (n, at))) {
            let mut x = vec![f32::NAN; n];
            x[at] = -1.0;
            assert_eq!(row_max(&x), -1.0);
        }
        assert_eq!(row_max(&[]), f32::NEG_INFINITY);
    }
}

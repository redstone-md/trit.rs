//! Reproducible random number generation (`torch.manual_seed` analogue).

use std::cell::RefCell;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

thread_local! {
    static RNG: RefCell<StdRng> = RefCell::new(StdRng::from_entropy());
}

/// Seed the generator of the current thread.
pub fn manual_seed(seed: u64) {
    RNG.with(|r| *r.borrow_mut() = StdRng::seed_from_u64(seed));
}

/// Run `f` with the thread's generator.
pub fn with_rng<R>(f: impl FnOnce(&mut StdRng) -> R) -> R {
    RNG.with(|r| f(&mut r.borrow_mut()))
}

/// Uniform sample in `[lo, hi)`.
pub fn uniform(lo: f32, hi: f32) -> f32 {
    with_rng(|r| r.gen_range(lo..hi))
}

/// `len` normal samples.
pub fn normal_vec(len: usize, mean: f32, std: f32) -> Vec<f32> {
    let mut v = vec![0.0; len];
    fill_normal(&mut v, mean, std);
    v
}

/// `len` uniform samples in `[lo, hi)`.
pub fn uniform_vec(len: usize, lo: f32, hi: f32) -> Vec<f32> {
    let mut v = vec![0.0; len];
    fill_uniform(&mut v, lo, hi);
    v
}

/// Fill a buffer with standard normal samples (Box–Muller).
pub fn fill_normal(out: &mut [f32], mean: f32, std: f32) {
    with_rng(|r| {
        let (pairs, rest) = out.as_chunks_mut::<2>();
        for pair in pairs {
            let (a, b) = box_muller(r);
            *pair = [mean + std * a, mean + std * b];
        }
        if let Some(last) = rest.first_mut() {
            *last = mean + std * box_muller(r).0;
        }
    })
}

/// Fill a buffer with uniform samples in `[lo, hi)`.
pub fn fill_uniform(out: &mut [f32], lo: f32, hi: f32) {
    with_rng(|r| out.iter_mut().for_each(|v| *v = r.gen_range(lo..hi)))
}

/// Output `n` (from 1) of the SplitMix64 generator seeded with `state`:
/// the state advanced by `n` golden-ratio increments, then mixed. For each
/// `n` a bijection of `state` that spreads nearby states far apart; the
/// same on every platform.
pub fn splitmix64(state: u64, n: u64) -> u64 {
    let z = state.wrapping_add(n.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn box_muller(r: &mut StdRng) -> (f32, f32) {
    let u1: f32 = r.gen_range(f32::EPSILON..1.0);
    let u2: f32 = r.gen();
    let radius = (-2.0 * u1.ln()).sqrt();
    let theta = 2.0 * std::f32::consts::PI * u2;
    (radius * theta.cos(), radius * theta.sin())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeding_is_reproducible() {
        manual_seed(7);
        let mut a = vec![0.0; 9];
        fill_normal(&mut a, 0.0, 1.0);
        manual_seed(7);
        let mut b = vec![0.0; 9];
        fill_normal(&mut b, 0.0, 1.0);
        assert_eq!(a, b);
    }

    #[test]
    fn splitmix64_gives_the_reference_sequence() {
        let outputs = [1, 2, 3].map(|n| splitmix64(0, n));
        assert_eq!(outputs, [0xE220_A839_7B1D_CDAF, 0x6E78_9E6A_A1B9_65F4, 0x06C4_5D18_8009_454F]);
    }

    #[test]
    fn normal_moments() {
        manual_seed(1);
        let mut v = vec![0.0; 20000];
        fill_normal(&mut v, 1.0, 2.0);
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / v.len() as f32;
        assert!((mean - 1.0).abs() < 0.05);
        assert!((var.sqrt() - 2.0).abs() < 0.05);
    }
}

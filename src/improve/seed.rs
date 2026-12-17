//! Reproducible seeds for tasks and samples, derived from one run seed.

use crate::rng::splitmix64;

/// A seed derived from `base` and a path of `parts` (e.g. a task id and a
/// sample index): equal inputs give equal seeds on every platform, and
/// changing any part gives an unrelated seed.
pub fn derive_seed(base: u64, parts: &[u64]) -> u64 {
    let mix = |x| splitmix64(x, 1);
    parts.iter().fold(mix(base), |h, &p| mix(h ^ mix(p)))
}

/// 64-bit FNV-1a hash of `name`, for mixing names into seeds.
pub fn name_hash(name: &str) -> u64 {
    name.bytes().fold(0xCBF2_9CE4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeds_are_stable_and_sensitive_to_every_part() {
        // FNV-1a reference values.
        assert_eq!(name_hash(""), 0xCBF2_9CE4_8422_2325);
        assert_eq!(name_hash("a"), 0xAF63_DC4C_8601_EC8C);
        let s = derive_seed(7, &[1, 2]);
        // Pinned: task sets and samples of every run derive from these.
        assert_eq!((s, derive_seed(0, &[])), (17_454_042_800_205_077_828, 16_294_208_416_658_607_535));
        let others =
            [derive_seed(8, &[1, 2]), derive_seed(7, &[2, 1]), derive_seed(7, &[1, 3]), derive_seed(7, &[1]), derive_seed(7, &[1, 2, 0])];
        assert!(others.iter().all(|&o| o != s), "{s:x} {others:x?}");
    }
}

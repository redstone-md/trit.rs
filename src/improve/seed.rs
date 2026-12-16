//! Reproducible seeds for tasks and samples, derived from one run seed.

/// A seed derived from `base` and a path of `parts` (e.g. a task id and a
/// sample index): equal inputs give equal seeds on every platform, and
/// changing any part gives an unrelated seed.
pub fn derive_seed(base: u64, parts: &[u64]) -> u64 {
    parts.iter().fold(splitmix64(base), |h, &p| splitmix64(h ^ splitmix64(p)))
}

/// 64-bit FNV-1a hash of `name`, for mixing names into seeds.
pub fn name_hash(name: &str) -> u64 {
    name.bytes().fold(0xCBF2_9CE4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3))
}

/// SplitMix64 output function: a bijective, well-mixing step.
fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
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
        assert_eq!(s, derive_seed(7, &[1, 2]));
        let others =
            [derive_seed(8, &[1, 2]), derive_seed(7, &[2, 1]), derive_seed(7, &[1, 3]), derive_seed(7, &[1]), derive_seed(7, &[1, 2, 0])];
        assert!(others.iter().all(|&o| o != s), "{s:x} {others:x?}");
    }
}

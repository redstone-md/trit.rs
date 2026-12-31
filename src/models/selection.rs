//! Which cached positions a query attends over, by the scores of an indexer
//! (DSA of the MLA layers of GLM-5 and DeepSeek-V3.2, QSA of Qwen4).

use rayon::prelude::*;

use super::config::IndexerConfig;
use crate::kernels::vector::dot;

/// The indexer rows cached for `len` positions of one sequence: `width`
/// values each, of which the first are the position's key. That of the last
/// position of a complete group is the key of the group.
pub(super) struct Keys<'a> {
    pub rows: &'a [f32],
    pub width: usize,
    pub len: usize,
}

/// Positions that each of the `t` query rows of one sequence attends over,
/// ascending: those of its `topk / pool` best groups among the complete ones
/// (its own position included), then those of the unfinished group. The
/// queries' own positions are the last of `keys`. Scores are sums over the
/// heads, multiplied by `weights` (`[t, heads]`) if there are any.
pub(super) fn select(cfg: &IndexerConfig, keys: Keys<'_>, queries: &[f32], weights: Option<&[f32]>, t: usize) -> Vec<Vec<u32>> {
    let IndexerConfig { heads, head_dim: dim, topk, pool } = *cfg;
    let best = topk / pool;
    let inv = 1.0 / (dim as f32).sqrt();
    let score = |row: usize, group: usize| -> f32 {
        let key = &keys.rows[((group + 1) * pool - 1) * keys.width..][..dim];
        let heads = (row * heads..(row + 1) * heads).zip(queries[row * heads * dim..].chunks_exact(dim));
        heads.map(|(i, q)| weights.map_or(1.0, |w| w[i]) * (dot(q, key) * inv).max(0.0)).sum()
    };
    (0..t)
        .into_par_iter()
        .map(|i| {
            let eligible = keys.len - t + i + 1;
            let groups = eligible / pool;
            let chosen: Vec<u32> = if groups <= best {
                (0..groups as u32).collect()
            } else {
                topk_positions(&(0..groups).map(|g| score(i, g)).collect::<Vec<_>>(), best)
            };
            let pool = pool as u32;
            chosen.into_iter().flat_map(|g| g * pool..(g + 1) * pool).chain(groups as u32 * pool..eligible as u32).collect()
        })
        .collect()
}

/// The `k` best positions of `scores` — by descending score, ties by ascending
/// position — returned in ascending order, so attention over them iterates the
/// cache rows in the same order dense attention would (bitwise reproducible,
/// cache-friendly).
fn topk_positions(scores: &[f32], k: usize) -> Vec<u32> {
    let mut order: Vec<u32> = (0..scores.len() as u32).collect();
    order.sort_by(|&a, &b| scores[b as usize].total_cmp(&scores[a as usize]).then(a.cmp(&b)));
    order.truncate(k.min(scores.len()));
    order.sort_unstable();
    order
}

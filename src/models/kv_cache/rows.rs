//! Several sequences in one cache: a prompt's cache forked into rows that
//! continue it independently (batched sampling), and finished rows dropped.

use super::{KvCache, LayerState};
use crate::{bail, Result};

impl KvCache {
    /// Sequences (batch entries) the cache holds.
    pub fn rows(&self) -> usize {
        let batch = |l: &LayerState| match l {
            LayerState::Attention(c) => Some(c.batch),
            LayerState::Linear(s) => Some(s.batch),
            LayerState::Shared(_) => None,
        };
        self.layers.iter().find_map(batch).unwrap_or(1)
    }

    /// A cache of `n` rows that each continue the positions of this
    /// single-row cache, with room for `capacity` positions per row (at least
    /// [`KvCache::len`]): `n` continuations of a prompt that was processed once.
    ///
    /// Fails with recurrent layers (their states and checkpoints would need
    /// copies per row), for a cache of several rows, during a speculation
    /// ([`KvCache::speculate`]), for no rows, or when `capacity` is below the
    /// cached length.
    pub fn fork_rows(&self, n: usize, capacity: usize) -> Result<KvCache> {
        if self.has_linear() {
            bail!(Config, "the states of recurrent layers cannot be forked into rows");
        }
        if self.rows() != 1 || self.speculation.is_some() {
            bail!(Config, "only a single-row cache outside a speculation can be forked");
        }
        if n == 0 || capacity < self.len {
            bail!(Config, "cannot fork {} cached positions into {n} rows of {capacity}", self.len);
        }
        let layers = self
            .layers
            .iter()
            .map(|l| match l {
                LayerState::Attention(c) => LayerState::Attention(c.fork(n, capacity)),
                LayerState::Shared(source) => LayerState::Shared(*source),
                LayerState::Linear(_) => unreachable!("recurrent layers are refused above"),
            })
            .collect();
        Ok(KvCache {
            layers,
            ngrams: None,
            capacity,
            dtype: self.dtype,
            len: self.len,
            checkpoints: self.checkpoints.clone(),
            max_checkpoints: self.max_checkpoints,
            spared: None,
            speculation: None,
            rope_marks: self.rope_marks.clone(),
        })
    }

    /// Keep the rows `rows` (at least one): row `j` takes the positions of
    /// row `rows[j]`, which must not come before it (`rows[j] >= j`), e.g.
    /// the rows still decoding in order, or the last ones moved into the
    /// places of finished ones (which copies the fewest positions). Every row
    /// keeps [`KvCache::len`] positions.
    ///
    /// # Panics
    /// If `rows` is empty, names a row the cache does not hold or moves a
    /// row back, or with recurrent layers.
    pub fn retain_rows(&mut self, rows: &[usize]) {
        assert!(!rows.is_empty(), "a cache keeps at least one row");
        assert!(!self.has_linear(), "the rows of recurrent layers cannot be rearranged");
        self.attention_mut().for_each(|c| c.retain_rows(rows));
    }
}

#[cfg(test)]
mod tests {
    use super::super::layer::Store;
    use super::*;
    use crate::dtype::DType;
    use crate::models::kv_cache::LayerCache;
    use crate::models::TransformerConfig;

    /// The keys of every row of `c` as `f32`, `[rows][len · kv_dim]`.
    fn keys(c: &LayerCache) -> Vec<Vec<f32>> {
        let n = c.len * c.kv_dim;
        let dtype = match &c.keys {
            Store::F32(_) => DType::F32,
            Store::Half(_, half) => half.dtype(),
        };
        (0..c.batch).map(|b| dtype.decode_f32(&c.keys.raw(b * c.batch_stride()..b * c.batch_stride() + n)).unwrap()).collect()
    }

    #[test]
    fn forked_rows_copy_the_prefix_and_rearrange() {
        for dtype in [DType::F32, DType::F16] {
            let kv_dim = 4;
            let mut one = LayerCache::new(1, 6, kv_dim, dtype, 0);
            let prefix: Vec<f32> = (0..2 * kv_dim).map(|i| i as f32).collect();
            one.append(&prefix, &prefix, 2);
            let mut rows = one.fork(3, 4);
            // Each row continues with a position of its own.
            let next: Vec<f32> = (0..3 * kv_dim).map(|i| 100.0 + (i / kv_dim) as f32).collect();
            rows.append(&next, &next, 1);
            let row = |r: usize| [prefix.clone(), vec![100.0 + r as f32; kv_dim]].concat();
            assert_eq!(keys(&rows), [row(0), row(1), row(2)], "{dtype}");
            // Row 2 moves into the place of finished row 1.
            rows.retain_rows(&[0, 2]);
            assert_eq!(keys(&rows), [row(0), row(2)], "{dtype}");
            rows.retain_rows(&[1]);
            assert_eq!(keys(&rows), [row(2)], "{dtype}");
        }
    }

    #[test]
    fn caches_fork_into_rows_unless_recurrent() {
        let config = TransformerConfig::new(20, 16, 2, 2, 1, 64);
        let mut cache = KvCache::new(&config, 1, 64, DType::F32).unwrap();
        cache.advance(5);
        cache.set_position(3, 7);
        let mut rows = cache.fork_rows(4, 16).unwrap();
        assert_eq!((rows.rows(), rows.len(), rows.capacity(), rows.next_position()), (4, 5, 16, 9));
        rows.retain_rows(&[1, 3]);
        assert_eq!(rows.rows(), 2);
        assert!(rows.fork_rows(2, 16).is_err(), "several rows");
        assert!(cache.fork_rows(2, 4).is_err(), "no room for the prefix");
        assert!(cache.fork_rows(0, 16).is_err(), "no rows");
        let hybrid = KvCache::new(&crate::testing::tiny_hybrid_config(20, 64), 1, 64, DType::F32).unwrap();
        assert!(hybrid.fork_rows(2, 64).is_err(), "recurrent layers");
    }

    #[test]
    #[should_panic(expected = "cannot be kept in place")]
    fn rows_cannot_move_back() {
        let config = TransformerConfig::new(20, 16, 1, 2, 1, 64);
        let mut rows = KvCache::new(&config, 1, 64, DType::F32).unwrap().fork_rows(3, 8).unwrap();
        rows.retain_rows(&[1, 0]);
    }
}

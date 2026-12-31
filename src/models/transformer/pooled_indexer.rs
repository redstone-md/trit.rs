//! Indexer of grouped-query attention layers (QSA, Qwen4): top-k selection of
//! the cached positions, in groups of consecutive tokens.
//!
//! The key of a group is the mean of its tokens' keys, normalised and rotated
//! as at the group's first position. Every token's own key is cached until the
//! token that completes the group has its key replaced by the group's: cutting
//! the cache back into a group removes that token too, so the keys of the
//! others are still there to average anew. Inference only.

use super::factory::LayerFactory;
use super::names::{K_NORM, K_PROJ, Q_NORM, Q_PROJ};
use super::INIT_STD;
use crate::kernels::vector::axpy;
use crate::models::config::IndexerConfig;
use crate::models::kv_cache::LayerCache;
use crate::models::selection::{select, Keys};
use crate::nn::functional as F;
use crate::nn::{join_path, Forward, Module, Positions, Projection, ProjectionKind, RMSNorm, RotaryEmbedding};
use crate::tensor::Tensor;
use crate::Result;

pub(super) struct PooledIndexer {
    q_proj: Box<dyn Projection>,
    k_proj: Box<dyn Projection>,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    cfg: IndexerConfig,
}

impl PooledIndexer {
    pub(super) fn build(f: &mut LayerFactory<'_>, path: &str, cfg: IndexerConfig) -> Result<Self> {
        let h = f.cfg.hidden_size;
        let mut dense = |name: &str, out: usize| f.projection(&join_path(path, name), h, out, ProjectionKind::Dense, INIT_STD);
        let (q_proj, k_proj) = (dense(Q_PROJ, cfg.heads * cfg.head_dim)?, dense(K_PROJ, cfg.head_dim)?);
        let mut norm = |name: &str| f.norm_of(&join_path(path, name), cfg.head_dim);
        Ok(Self { q_proj, k_proj, q_norm: norm(Q_NORM)?, k_norm: norm(K_NORM)?, cfg })
    }

    /// Values to cache per token.
    pub(super) fn key_dim(&self) -> usize {
        self.cfg.head_dim
    }

    /// Whether a query among `len` positions may have to choose between them.
    pub(super) fn is_needed(&self, len: usize) -> bool {
        len / self.cfg.pool > self.cfg.topk / self.cfg.pool
    }

    /// Cache the keys of the inputs `x: [B, T, H]`, the last positions of
    /// `cache`, the first of them at rotary position `start`.
    pub(super) fn cache_keys(&self, x: &Tensor, rope: &RotaryEmbedding, start: usize, cache: &mut LayerCache) {
        let (pool, dim, t) = (self.cfg.pool, self.cfg.head_dim, x.size(1));
        cache.append_indexer(&self.k_proj.forward(x).data(), t);
        let from = cache.len() - t;
        let first = from / pool;
        for b in 0..x.size(0) {
            for (i, group) in cache.indexer_rows_mut(b).chunks_exact_mut(pool * dim).enumerate().skip(first) {
                let mut mean = vec![0.0f32; dim];
                group.chunks_exact(dim).for_each(|key| axpy(1.0 / pool as f32, key, &mut mean));
                let key = self.k_norm.forward(&Tensor::from_vec(mean, [1, 1, 1, dim]));
                let key = rope.apply(&key, start + i * pool - from);
                group[(pool - 1) * dim..].copy_from_slice(&key.data());
            }
        }
    }

    /// The positions of `cache` that each of the last ones, with the inputs
    /// `x: [B, T, H]`, attends over.
    pub(super) fn select(&self, x: &Tensor, rope: &RotaryEmbedding, positions: &Positions<'_>, cache: &LayerCache) -> Vec<Vec<u32>> {
        let (dim, t) = (self.cfg.head_dim, x.size(1));
        let queries = rope.apply_at(&self.q_norm.forward(&F::split_heads(&self.q_proj.forward(x), self.cfg.heads)), positions);
        let queries = queries.data();
        let of = |b: usize| {
            let keys = Keys { rows: cache.indexer_rows(b), width: dim, len: cache.len() };
            select(&self.cfg, keys, &queries[b * t * self.cfg.heads * dim..], None, t)
        };
        (0..x.size(0)).flat_map(of).collect()
    }
}

impl Module for PooledIndexer {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            (Q_PROJ.into(), self.q_proj.as_ref() as &dyn Module),
            (K_PROJ.into(), self.k_proj.as_ref()),
            (Q_NORM.into(), &self.q_norm),
            (K_NORM.into(), &self.k_norm),
        ]
    }
}

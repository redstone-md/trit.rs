//! Key/value cache for autoregressive decoding.

use super::config::TransformerConfig;
use crate::dtype::F32_BYTES;

/// Cached keys and values of one layer, `[batch, capacity, kv_heads, head_dim]`.
pub struct LayerCache {
    keys: Vec<f32>,
    values: Vec<f32>,
    len: usize,
    capacity: usize,
    batch: usize,
    kv_dim: usize,
}

impl LayerCache {
    fn new(batch: usize, capacity: usize, kv_dim: usize) -> Self {
        let n = batch * capacity * kv_dim;
        Self { keys: vec![0.0; n], values: vec![0.0; n], len: 0, capacity, batch, kv_dim }
    }

    /// Append `t` new positions of `[batch, t, kv_dim]` keys and values.
    pub fn append(&mut self, keys: &[f32], values: &[f32], t: usize) {
        assert!(self.len + t <= self.capacity, "KV cache overflow: {} + {t} > {}", self.len, self.capacity);
        let row = t * self.kv_dim;
        for b in 0..self.batch {
            let dst = (b * self.capacity + self.len) * self.kv_dim;
            self.keys[dst..dst + row].copy_from_slice(&keys[b * row..(b + 1) * row]);
            self.values[dst..dst + row].copy_from_slice(&values[b * row..(b + 1) * row]);
        }
        self.len += t;
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Elements between consecutive batch entries.
    pub fn batch_stride(&self) -> usize {
        self.capacity * self.kv_dim
    }

    pub fn keys(&self) -> &[f32] {
        &self.keys
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }
}

/// Per-layer caches of a whole model.
pub struct KvCache {
    layers: Vec<LayerCache>,
    capacity: usize,
}

impl KvCache {
    pub fn new(config: &TransformerConfig, batch: usize, capacity: usize) -> Self {
        let layers = (0..config.num_layers).map(|_| LayerCache::new(batch, capacity, config.kv_dim())).collect();
        Self { layers, capacity }
    }

    /// Number of cached positions.
    pub fn len(&self) -> usize {
        self.layers.first().map_or(0, LayerCache::len)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn remaining(&self) -> usize {
        self.capacity - self.len()
    }

    pub fn layer_mut(&mut self, i: usize) -> &mut LayerCache {
        &mut self.layers[i]
    }

    /// Forget positions after `len` (e.g. to reuse a shared prompt prefix).
    pub fn truncate(&mut self, len: usize) {
        self.layers.iter_mut().for_each(|l| l.len = l.len.min(len));
    }

    pub fn clear(&mut self) {
        self.truncate(0);
    }

    pub fn memory_bytes(&self) -> usize {
        self.layers.iter().map(|l| (l.keys.len() + l.values.len()) * F32_BYTES).sum()
    }
}

//! Key/value cache for autoregressive decoding.
//!
//! Keys and values are stored in `f32`, `f16` or `bf16`. At long contexts the
//! cache is read in full for every generated token and outweighs the ternary
//! weights, so 16-bit storage (the default on CPUs with F16C, as in
//! llama.cpp) halves both its memory and the attention's memory traffic.

use super::config::TransformerConfig;
use crate::dtype::{DType, Half};
use crate::kernels::attention::{self, AttentionShape, HalfBuffer};
use crate::kernels::half;
use crate::{bail, Result};

/// Element storage of one cached tensor.
enum Store {
    F32(Vec<f32>),
    Half(Vec<u8>, Half),
}

impl Store {
    fn new(dtype: DType, len: usize) -> Self {
        match Half::of(dtype) {
            Some(half) => Self::Half(vec![0; len * half.dtype().float_size().expect("16-bit")], half),
            None => Self::F32(vec![0.0; len]),
        }
    }

    /// Overwrite elements `at..at + src.len()`.
    fn write(&mut self, at: usize, src: &[f32]) {
        match self {
            Self::F32(data) => data[at..at + src.len()].copy_from_slice(src),
            Self::Half(data, half) => {
                let size = half.dtype().float_size().expect("16-bit");
                half.encode_into(src, &mut data[at * size..(at + src.len()) * size]);
            }
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Self::F32(data) => std::mem::size_of_val(data.as_slice()),
            Self::Half(data, _) => data.len(),
        }
    }
}

/// Cached keys and values of one layer, `[batch, capacity, kv_heads, head_dim]`.
pub struct LayerCache {
    keys: Store,
    values: Store,
    len: usize,
    capacity: usize,
    batch: usize,
    kv_dim: usize,
}

impl LayerCache {
    fn new(batch: usize, capacity: usize, kv_dim: usize, dtype: DType) -> Self {
        let n = batch * capacity * kv_dim;
        Self { keys: Store::new(dtype, n), values: Store::new(dtype, n), len: 0, capacity, batch, kv_dim }
    }

    /// Append `t` new positions of `[batch, t, kv_dim]` keys and values.
    pub fn append(&mut self, keys: &[f32], values: &[f32], t: usize) {
        assert!(self.len + t <= self.capacity, "KV cache overflow: {} + {t} > {}", self.len, self.capacity);
        let row = t * self.kv_dim;
        for b in 0..self.batch {
            let dst = (b * self.capacity + self.len) * self.kv_dim;
            self.keys.write(dst, &keys[b * row..(b + 1) * row]);
            self.values.write(dst, &values[b * row..(b + 1) * row]);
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

    /// Attention of queries `q` over the cached positions (see
    /// [`attention::forward`]); `shape.kv_batch_stride` must be [`Self::batch_stride`].
    pub fn attend(&self, shape: &AttentionShape, q: &[f32], out: &mut [f32]) {
        assert_eq!(shape.kv_batch_stride, self.batch_stride(), "attention shape does not match the cache");
        assert!(shape.kv_len <= self.len, "attending past the cached positions");
        match (&self.keys, &self.values) {
            (Store::F32(k), Store::F32(v)) => attention::forward(shape, q, &k[..], &v[..], out, None),
            (Store::Half(k, half), Store::Half(v, _)) => {
                let (k, v) = (HalfBuffer { data: k, half: *half }, HalfBuffer { data: v, half: *half });
                attention::forward(shape, q, &k, &v, out, None)
            }
            _ => unreachable!("keys and values share a dtype"),
        }
    }
}

/// Per-layer caches of a whole model.
pub struct KvCache {
    layers: Vec<LayerCache>,
    capacity: usize,
    dtype: DType,
}

impl KvCache {
    /// Storage type used unless asked otherwise: `f16` where the 16-bit
    /// kernels are vectorised, else `f32` (widening without SIMD costs more
    /// than the halved memory traffic saves).
    pub fn default_dtype() -> DType {
        if half::has_simd() {
            DType::F16
        } else {
            DType::F32
        }
    }

    pub fn new(config: &TransformerConfig, batch: usize, capacity: usize, dtype: DType) -> Result<Self> {
        Self::check_dtype(dtype)?;
        let layers = (0..config.num_layers).map(|_| LayerCache::new(batch, capacity, config.kv_dim(), dtype)).collect();
        Ok(Self { layers, capacity, dtype })
    }

    /// Fails unless `dtype` can hold cached keys and values.
    pub fn check_dtype(dtype: DType) -> Result<()> {
        if dtype != DType::F32 && Half::of(dtype).is_none() {
            bail!(Config, "KV cache type must be f32, f16 or bf16, got {dtype}");
        }
        Ok(())
    }

    pub fn dtype(&self) -> DType {
        self.dtype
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
        self.layers.iter().map(|l| l.keys.bytes() + l.values.bytes()).sum()
    }
}

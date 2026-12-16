//! Cached keys and values of one attention layer.

use std::collections::BTreeMap;

use crate::dtype::{DType, Half};
use crate::kernels::attention::{self, AttentionShape, HalfBuffer};
use crate::tensor::Tensor;

/// Keys and values `[B, T, kv_heads, head_dim]` that the sources of KV
/// sharing computed in a forward pass without a cache, by layer.
pub type SharedKv = BTreeMap<usize, (Tensor, Tensor)>;

/// Where an attention layer finds the keys and values of a forward pass.
pub enum AttentionKv<'a> {
    /// No cache (a pass over whole sequences): the layer computes its own,
    /// and sources of KV sharing leave theirs here for the layers reusing them.
    Pass(&'a mut SharedKv),
    /// The layer's cache, which the pass's keys and values are appended to.
    Cache(&'a mut LayerCache),
    /// The cache of the layer a KV-shared layer takes its keys and values
    /// from, which already holds the pass's positions.
    Shared(&'a LayerCache),
}

/// Element storage of one cached tensor.
pub(super) enum Store {
    F32(Vec<f32>),
    Half(Vec<u8>, Half),
}

impl Store {
    /// Elements the store was allocated for (0 for the shared-keys MLA values).
    pub(super) fn len(&self) -> usize {
        match self {
            Self::F32(data) => data.len(),
            Self::Half(data, half) => data.len() / half.dtype().float_size().unwrap_or(2).max(1),
        }
    }

    pub(super) fn new(dtype: DType, len: usize) -> Self {
        match Half::of(dtype) {
            Some(half) => Self::Half(vec![0; len * half.dtype().float_size().expect("16-bit")], half),
            None => Self::F32(vec![0.0; len]),
        }
    }

    /// Overwrite elements `at..at + src.len()`.
    pub(super) fn write(&mut self, at: usize, src: &[f32]) {
        match self {
            Self::F32(data) => data[at..at + src.len()].copy_from_slice(src),
            Self::Half(data, half) => {
                let size = half.dtype().float_size().expect("16-bit");
                half.encode_into(src, &mut data[at * size..(at + src.len()) * size]);
            }
        }
    }

    pub(super) fn bytes(&self) -> usize {
        match self {
            Self::F32(data) => std::mem::size_of_val(data.as_slice()),
            Self::Half(data, _) => data.len(),
        }
    }

    /// Little-endian bytes of elements `range` (as stored).
    pub(super) fn raw(&self, range: std::ops::Range<usize>) -> Vec<u8> {
        match self {
            Self::F32(data) => DType::F32.encode_f32(&data[range]).expect("a float type"),
            Self::Half(data, half) => {
                let size = half.dtype().float_size().expect("16-bit");
                data[range.start * size..range.end * size].to_vec()
            }
        }
    }

    /// Overwrite elements from `at` on with little-endian `bytes` of the stored type.
    pub(super) fn write_raw(&mut self, at: usize, bytes: &[u8]) {
        match self {
            Self::F32(data) => {
                let values = DType::F32.decode_f32(bytes).expect("a float type");
                data[at..at + values.len()].copy_from_slice(&values);
            }
            Self::Half(data, half) => {
                let size = half.dtype().float_size().expect("16-bit");
                data[at * size..at * size + bytes.len()].copy_from_slice(bytes);
            }
        }
    }
}

/// Cached keys and values of one layer, `[batch, capacity, kv_heads, head_dim]`.
pub struct LayerCache {
    pub(super) keys: Store,
    pub(super) values: Store,
    /// DSA indexer keys `[batch, capacity, indexer_dim]`, always f32: the
    /// top-k selection is discrete, so the keys must not be quantized less
    /// exactly than the reference (unlike the attention operands themselves).
    pub(super) indexer: Store,
    pub(super) len: usize,
    capacity: usize,
    pub(super) batch: usize,
    pub(super) kv_dim: usize,
    indexer_dim: usize,
}

impl LayerCache {
    pub(super) fn new(batch: usize, capacity: usize, kv_dim: usize, dtype: DType) -> Self {
        let n = batch * capacity * kv_dim;
        Self {
            keys: Store::new(dtype, n),
            values: Store::new(dtype, n),
            indexer: Store::new(DType::F32, 0),
            len: 0,
            capacity,
            batch,
            kv_dim,
            indexer_dim: 0,
        }
    }

    /// Cache whose values are the keys (MLA: the compressed latent rows serve
    /// as both) — the values store is not allocated, halving the layer's memory.
    /// `indexer_dim` allocates the DSA indexer key rows alongside.
    pub(super) fn new_shared(batch: usize, capacity: usize, kv_dim: usize, dtype: DType, indexer_dim: usize) -> Self {
        let n = batch * capacity * kv_dim;
        Self {
            keys: Store::new(dtype, n),
            values: Store::new(dtype, 0),
            indexer: Store::new(DType::F32, batch * capacity * indexer_dim),
            len: 0,
            capacity,
            batch,
            kv_dim,
            indexer_dim,
        }
    }

    /// Whether the values are the keys (see [`Self::new_shared`]).
    pub(super) fn shared(&self) -> bool {
        self.values.len() == 0
    }

    /// The store attention reads values from (the keys when shared).
    fn value_store(&self) -> &Store {
        if self.shared() {
            &self.keys
        } else {
            &self.values
        }
    }

    /// Append `t` new positions of `[batch, t, kv_dim]` keys and values.
    pub fn append(&mut self, keys: &[f32], values: &[f32], t: usize) {
        assert!(self.len + t <= self.capacity, "KV cache overflow: {} + {t} > {}", self.len, self.capacity);
        let row = t * self.kv_dim;
        for b in 0..self.batch {
            let dst = (b * self.capacity + self.len) * self.kv_dim;
            self.keys.write(dst, &keys[b * row..(b + 1) * row]);
            if !self.shared() {
                self.values.write(dst, &values[b * row..(b + 1) * row]);
            }
        }
        self.len += t;
    }

    /// Indexer keys of the `t` positions the last [`Self::append`] added
    /// (`[batch, t, indexer_dim]`).
    pub fn append_indexer(&mut self, keys: &[f32], t: usize) {
        if self.indexer_dim == 0 {
            return;
        }
        let row = t * self.indexer_dim;
        for b in 0..self.batch {
            let dst = (b * self.capacity + self.len - t) * self.indexer_dim;
            self.indexer.write(dst, &keys[b * row..(b + 1) * row]);
        }
    }

    /// Indexer keys of batch entry `b`, positions `0..len` (`[len, indexer_dim]`).
    pub fn indexer_keys(&self, b: usize) -> &[f32] {
        let Store::F32(data) = &self.indexer else { unreachable!("indexer keys are f32") };
        &data[b * self.capacity * self.indexer_dim..b * self.capacity * self.indexer_dim + self.len * self.indexer_dim]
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

    /// [`Self::attend`] over explicitly selected positions (DSA indexer).
    pub fn attend_indexed(&self, shape: &AttentionShape, q: &[f32], indices: &[&[u32]], out: &mut [f32]) {
        match (&self.keys, self.value_store()) {
            (Store::F32(k), Store::F32(v)) => attention::forward_indexed(shape, q, &k[..], &v[..], indices, out),
            (Store::Half(k, half), Store::Half(v, _)) => {
                let (k, v) = (HalfBuffer { data: k, half: *half }, HalfBuffer { data: v, half: *half });
                attention::forward_indexed(shape, q, &k, &v, indices, out)
            }
            _ => unreachable!("keys and values share a dtype"),
        }
    }

    /// Attention of queries `q` over the cached positions (see
    /// [`attention::forward`]); `shape.kv_batch_stride` must be [`Self::batch_stride`].
    pub fn attend(&self, shape: &AttentionShape, q: &[f32], out: &mut [f32]) {
        assert_eq!(shape.kv_batch_stride, self.batch_stride(), "attention shape does not match the cache");
        assert!(shape.kv_len <= self.len, "attending past the cached positions");
        match (&self.keys, self.value_store()) {
            (Store::F32(k), Store::F32(v)) => attention::forward(shape, q, &k[..], &v[..], out, None),
            (Store::Half(k, half), Store::Half(v, _)) => {
                let (k, v) = (HalfBuffer { data: k, half: *half }, HalfBuffer { data: v, half: *half });
                attention::forward(shape, q, &k, &v, out, None)
            }
            _ => unreachable!("keys and values share a dtype"),
        }
    }
}

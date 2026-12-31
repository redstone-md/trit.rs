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

    /// A zeroed store of `len` elements of the same type.
    fn like(&self, len: usize) -> Self {
        match self {
            Self::F32(_) => Self::F32(vec![0.0; len]),
            Self::Half(_, half) => Self::Half(vec![0; len * half.dtype().float_size().expect("16-bit")], *half),
        }
    }

    /// Copy elements `src..src + len` of `from`, a store of the same type, to `at..at + len`.
    fn copy_from(&mut self, at: usize, from: &Self, src: usize, len: usize) {
        match (self, from) {
            (Self::F32(dst), Self::F32(from)) => dst[at..at + len].copy_from_slice(&from[src..src + len]),
            (Self::Half(dst, half), Self::Half(from, _)) => {
                let size = half.dtype().float_size().expect("16-bit");
                dst[at * size..(at + len) * size].copy_from_slice(&from[src * size..(src + len) * size]);
            }
            _ => unreachable!("the stores of a cache share a dtype"),
        }
    }

    /// Copy elements `src..src + len` to `at..at + len` (the ranges may overlap).
    fn copy_within(&mut self, src: usize, at: usize, len: usize) {
        match self {
            Self::F32(data) => data.copy_within(src..src + len, at),
            Self::Half(data, half) => {
                let size = half.dtype().float_size().expect("16-bit");
                data.copy_within(src * size..(src + len) * size, at * size);
            }
        }
    }
}

/// Cached keys and values of one layer, `[batch, capacity, kv_heads, head_dim]`.
pub struct LayerCache {
    pub(super) keys: Store,
    pub(super) values: Store,
    /// DSA indexer rows (keys, and the gates to pool them with)
    /// `[batch, capacity, indexer_dim]`, always f32: the
    /// top-k selection is discrete, so the keys must not be quantized less
    /// exactly than the reference (unlike the attention operands themselves).
    pub(super) indexer: Store,
    pub(super) len: usize,
    capacity: usize,
    pub(super) batch: usize,
    pub(super) kv_dim: usize,
    pub(super) indexer_dim: usize,
}

impl LayerCache {
    /// Cache of keys and values, and of the keys of an indexer if they have
    /// any width.
    pub(in crate::models) fn new(batch: usize, capacity: usize, kv_dim: usize, dtype: DType, indexer_dim: usize) -> Self {
        let n = batch * capacity * kv_dim;
        Self {
            keys: Store::new(dtype, n),
            values: Store::new(dtype, n),
            indexer: Store::new(DType::F32, batch * capacity * indexer_dim),
            len: 0,
            capacity,
            batch,
            kv_dim,
            indexer_dim,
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

    /// Indexer rows of batch entry `b`, positions `0..len` (`[len, indexer_dim]`).
    pub fn indexer_rows(&self, b: usize) -> &[f32] {
        let Store::F32(data) = &self.indexer else { unreachable!("indexer rows are f32") };
        &data[b * self.capacity * self.indexer_dim..][..self.len * self.indexer_dim]
    }

    /// [`Self::indexer_rows`], to be changed.
    pub fn indexer_rows_mut(&mut self, b: usize) -> &mut [f32] {
        let Store::F32(data) = &mut self.indexer else { unreachable!("indexer rows are f32") };
        &mut data[b * self.capacity * self.indexer_dim..][..self.len * self.indexer_dim]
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

    /// Elements per position of the keys, the values (0 when they are the
    /// keys) and the indexer rows.
    fn widths(&self) -> [usize; 3] {
        [self.kv_dim, if self.shared() { 0 } else { self.kv_dim }, self.indexer_dim]
    }

    /// A cache of `rows` batch entries with room for `capacity` positions
    /// (at least [`Self::len`]), each holding a copy of the positions of this
    /// single-entry cache.
    pub(super) fn fork(&self, rows: usize, capacity: usize) -> Self {
        assert!(self.batch == 1 && capacity >= self.len, "forking {} entries of {} positions into {capacity}", self.batch, self.len);
        let widths = self.widths();
        let [k, v, i] = widths.map(|w| rows * capacity * w);
        let mut fork = Self {
            keys: self.keys.like(k),
            values: self.values.like(v),
            indexer: self.indexer.like(i),
            len: self.len,
            capacity,
            batch: rows,
            kv_dim: self.kv_dim,
            indexer_dim: self.indexer_dim,
        };
        for row in 0..rows {
            let stores = [&mut fork.keys, &mut fork.values, &mut fork.indexer].into_iter().zip([&self.keys, &self.values, &self.indexer]);
            for ((dst, src), w) in stores.zip(widths) {
                dst.copy_from(row * capacity * w, src, 0, self.len * w);
            }
        }
        fork
    }

    /// Keep the batch entries `rows`: entry `j` takes the positions of entry
    /// `rows[j]`, which must not come before it (`rows[j] >= j`), so that
    /// every entry is read before it is overwritten.
    pub(super) fn retain_rows(&mut self, rows: &[usize]) {
        let valid = rows.iter().enumerate().all(|(j, &r)| j <= r && r < self.batch);
        assert!(valid, "rows {rows:?} of {} cannot be kept in place", self.batch);
        let (widths, capacity, len) = (self.widths(), self.capacity, self.len);
        for (j, &r) in rows.iter().enumerate().filter(|&(j, &r)| j != r) {
            for (store, w) in [&mut self.keys, &mut self.values, &mut self.indexer].into_iter().zip(widths) {
                store.copy_within(r * capacity * w, j * capacity * w, len * w);
            }
        }
        self.batch = rows.len();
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

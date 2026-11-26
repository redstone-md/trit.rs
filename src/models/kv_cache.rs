//! Key/value cache for autoregressive decoding.
//!
//! Keys and values are stored in `f32`, `f16` or `bf16`. At long contexts the
//! cache is read in full for every generated token and outweighs the ternary
//! weights, so 16-bit storage (the default on CPUs with F16C, as in
//! llama.cpp) halves both its memory and the attention's memory traffic.

use super::config::{LayerAttention, LinearAttentionConfig, TransformerConfig};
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

/// Recurrent state of one Gated DeltaNet layer, `[batch, ...]`.
#[derive(Clone)]
pub struct LinearState {
    /// The last `conv_kernel - 1` convolution inputs, `[batch, conv_dim, kernel - 1]`.
    pub conv: Vec<f32>,
    /// `[batch, value_heads, key_dim, value_dim]`.
    pub recurrent: Vec<f32>,
}

impl LinearState {
    /// Empty state of `batch` sequences.
    pub fn for_config(batch: usize, cfg: &LinearAttentionConfig) -> Self {
        Self {
            conv: vec![0.0; batch * cfg.conv_dim() * (cfg.conv_kernel - 1)],
            recurrent: vec![0.0; batch * cfg.value_heads * cfg.key_dim * cfg.value_dim],
        }
    }

    fn reset(&mut self) {
        self.conv.fill(0.0);
        self.recurrent.fill(0.0);
    }

    fn bytes(&self) -> usize {
        std::mem::size_of_val(self.conv.as_slice()) + std::mem::size_of_val(self.recurrent.as_slice())
    }
}

/// Cached context of one layer.
pub enum LayerState {
    Attention(LayerCache),
    Linear(LinearState),
}

/// Per-layer caches of a whole model.
///
/// Attention layers can be cut back to any earlier position; recurrent
/// (linear-attention) layers cannot, so [`KvCache::checkpoint`] keeps a copy
/// of their state to which [`KvCache::truncate`] can return.
pub struct KvCache {
    layers: Vec<LayerState>,
    capacity: usize,
    dtype: DType,
    len: usize,
    /// Position and linear-layer states saved by [`KvCache::checkpoint`].
    saved: Option<(usize, Vec<LinearState>)>,
    /// `(index, position)`: from cache index `index` on, rotary positions run
    /// consecutively from `position` (after images, whose tokens advance
    /// the position by less than their count). Empty: position = index.
    rope_marks: Vec<(usize, usize)>,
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
        let layers = (0..config.num_layers)
            .map(|i| match (config.layer_attention(i), &config.linear_attention) {
                (LayerAttention::Linear, Some(l)) => LayerState::Linear(LinearState::for_config(batch, l)),
                _ => LayerState::Attention(LayerCache::new(batch, capacity, config.kv_dim(), dtype)),
            })
            .collect();
        Ok(Self { layers, capacity, dtype, len: 0, saved: None, rope_marks: Vec::new() })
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
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn remaining(&self) -> usize {
        self.capacity - self.len
    }

    pub fn layer_mut(&mut self, i: usize) -> &mut LayerState {
        &mut self.layers[i]
    }

    /// Record that `tokens` more positions were processed by every layer.
    pub fn advance(&mut self, tokens: usize) {
        self.len += tokens;
    }

    /// Rotary position of the token at cache index `index` (the index itself
    /// unless images came before), for text tokens after the latest mark.
    fn position_at(&self, index: usize) -> usize {
        self.rope_marks.iter().rev().find(|&&(at, _)| at <= index).map_or(index, |&(at, pos)| pos + (index - at))
    }

    /// Rotary position of the next token (its cache index unless images came before).
    pub fn next_position(&self) -> usize {
        self.position_at(self.len)
    }

    /// Continue rotary positions at `position` from cache index `index` on
    /// (at most [`KvCache::len`]), dropping marks after it. Marking right
    /// after each image keeps the offset for any cut at or after the image.
    pub fn set_position(&mut self, index: usize, position: usize) {
        assert!(index <= self.len, "rotary mark past the cached positions");
        self.rope_marks.retain(|&(at, _)| at < index);
        if position != self.position_at(index) {
            self.rope_marks.push((index, position));
        }
    }

    fn linear_states(&self) -> Vec<LinearState> {
        self.layers.iter().filter_map(|l| if let LayerState::Linear(s) = l { Some(s.clone()) } else { None }).collect()
    }

    /// Whether some layers keep a recurrent state (see [`KvCache::checkpoint`]).
    pub fn has_linear(&self) -> bool {
        self.layers.iter().any(|l| matches!(l, LayerState::Linear(_)))
    }

    /// Remember the current position, so a later [`KvCache::truncate`] can
    /// return here even through recurrent layers (no-op without them).
    pub fn checkpoint(&mut self) {
        if self.has_linear() {
            self.saved = Some((self.len, self.linear_states()));
        }
    }

    /// Forget positions after `len` (e.g. to reuse a shared prompt prefix) and
    /// return the number of positions kept: `len` for pure attention models;
    /// with recurrent layers the latest checkpoint at or before `len`, else 0.
    pub fn truncate(&mut self, len: usize) -> usize {
        if len >= self.len {
            return self.len;
        }
        let keep = if !self.has_linear() {
            len
        } else {
            match &self.saved {
                Some((at, states)) if *at <= len => {
                    let mut states = states.iter();
                    for layer in &mut self.layers {
                        if let LayerState::Linear(s) = layer {
                            *s = states.next().expect("one saved state per linear layer").clone();
                        }
                    }
                    *at
                }
                _ => {
                    self.layers.iter_mut().for_each(|l| {
                        if let LayerState::Linear(s) = l {
                            s.reset()
                        }
                    });
                    self.saved = None;
                    0
                }
            }
        };
        for layer in &mut self.layers {
            if let LayerState::Attention(c) = layer {
                c.len = c.len.min(keep);
            }
        }
        self.len = keep;
        self.rope_marks.retain(|&(at, _)| at <= keep);
        keep
    }

    /// Forget everything, including layers a failed forward pass left ahead
    /// of [`KvCache::len`].
    pub fn clear(&mut self) {
        for layer in &mut self.layers {
            match layer {
                LayerState::Attention(c) => c.len = 0,
                LayerState::Linear(s) => s.reset(),
            }
        }
        self.len = 0;
        self.saved = None;
        self.rope_marks.clear();
    }

    pub fn memory_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match l {
                LayerState::Attention(c) => c.keys.bytes() + c.values.bytes(),
                // The live state and its checkpoint copy.
                LayerState::Linear(s) => 2 * s.bytes(),
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotary_marks_survive_cuts_after_each_image() {
        let config = crate::testing::tiny_vision_config(false);
        let mut cache = KvCache::new(&config, 1, 64, DType::F32).unwrap();
        // One feed of 20 tokens: an 8-token image ending at 6 (4 positions),
        // another ending at 14 (3 positions).
        cache.advance(20);
        cache.set_position(6, 2);
        cache.set_position(14, 5);
        assert_eq!(cache.next_position(), 11);
        // A cut between the images keeps the first offset only.
        assert_eq!(cache.truncate(10), 10);
        assert_eq!(cache.next_position(), 6);
        // Re-marking an index replaces later marks; a mark matching the
        // running position adds nothing.
        cache.advance(10);
        cache.set_position(6, 3);
        assert_eq!(cache.next_position(), 17);
        cache.set_position(20, 17);
        assert_eq!(cache.rope_marks, [(6, 3)]);
        cache.clear();
        assert_eq!(cache.next_position(), 0);
    }
}

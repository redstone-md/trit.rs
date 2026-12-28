//! Key/value cache for autoregressive decoding.
//!
//! Keys and values are stored in `f32`, `f16` or `bf16`. At long contexts the
//! cache is read in full for every generated token and outweighs the ternary
//! weights, so 16-bit storage (as in llama.cpp; the default where the 16-bit
//! kernels are vectorised, see [`KvCache::default_dtype`]) halves both its
//! memory and the attention's memory traffic.

mod layer;
mod linear;
mod rows;
mod state;

use std::sync::Arc;

pub use layer::{AttentionKv, LayerCache, SharedKv};
pub use linear::LinearState;
pub use state::{CacheShape, CacheState, StateLayout};

use linear::Snapshot;

use super::config::{LayerAttention, TransformerConfig};
use crate::dtype::{DType, Half};
use crate::kernels::half;
use crate::{bail, Result};

/// A position recorded by [`KvCache::checkpoint`] with the states of the
/// recurrent layers there (none without them). The states never change once
/// taken, so saved copies of the cache ([`CacheState`]) share them.
#[derive(Clone)]
struct Checkpoint {
    at: usize,
    states: Arc<Vec<Snapshot>>,
}

/// Prefix length a cache of `cached` positions keeps when cut to `len`:
/// `len` itself unless recurrent layers (`linear`) restrict it to the latest
/// of the ascending `checkpoints` at or before it (0 without one).
fn reachable(cached: usize, linear: bool, mut checkpoints: impl DoubleEndedIterator<Item = usize>, len: usize) -> usize {
    match () {
        _ if len >= cached => cached,
        _ if !linear => len,
        _ => checkpoints.rfind(|&at| at <= len).unwrap_or(0),
    }
}

/// Cached context of one layer.
pub enum LayerState {
    Attention(LayerCache),
    Linear(LinearState),
    /// A KV-shared layer (Gemma 4 E2B/E4B): it attends over the cache of
    /// the given earlier layer and stores nothing itself.
    Shared(usize),
}

/// Per-layer caches of a whole model.
///
/// Attention layers can be cut back to any earlier position; recurrent
/// (linear-attention) layers cannot, so [`KvCache::checkpoint`] keeps copies
/// of their state (at message boundaries) to which [`KvCache::truncate`] can
/// return, and [`KvCache::speculate`] makes the following passes revertible
/// to any position (speculative decoding). [`KvCache::save`] copies the
/// prefix up to the latest checkpoint out of the cache, to be restored later
/// ([`KvCache::restore`]), possibly from a file.
pub struct KvCache {
    layers: Vec<LayerState>,
    capacity: usize,
    dtype: DType,
    len: usize,
    /// Positions (ascending) recorded by [`KvCache::checkpoint`].
    checkpoints: Vec<Checkpoint>,
    /// Most checkpoints kept (see [`KvCache::checkpoint`]).
    max_checkpoints: usize,
    /// Position of a checkpoint to keep ([`KvCache::spare_checkpoint`]).
    spared: Option<usize>,
    /// Position of the running [`KvCache::speculate`].
    speculation: Option<usize>,
    /// `(index, position)`: from cache index `index` on, rotary positions run
    /// consecutively from `position` (after images, whose tokens advance
    /// the position by less than their count). Empty: position = index.
    rope_marks: Vec<(usize, usize)>,
}

impl KvCache {
    /// Checkpoints kept unless set otherwise ([`KvCache::set_max_checkpoints`]).
    pub const DEFAULT_CHECKPOINTS: usize = 4;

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
                _ if config.kv_shared(i) => LayerState::Shared(config.kv_source(i).expect("validated configs share with a source")),
                (LayerAttention::Linear, Some(l)) => LayerState::Linear(LinearState::for_config(batch, l)),
                // MLA rows are their own values: the compressed latent serves both
                // sides of the attention, so the values store is not allocated.
                _ if config.mla.is_some() => LayerState::Attention(LayerCache::new_shared(
                    batch,
                    capacity,
                    config.layer_kv_dim(i),
                    dtype,
                    config.layer_indexer_dim(i),
                )),
                _ => LayerState::Attention(LayerCache::new(batch, capacity, config.layer_kv_dim(i), dtype)),
            })
            .collect();
        Ok(Self {
            layers,
            capacity,
            dtype,
            len: 0,
            checkpoints: Vec::new(),
            max_checkpoints: Self::DEFAULT_CHECKPOINTS,
            spared: None,
            speculation: None,
            rope_marks: Vec::new(),
        })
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

    /// The cache attention layer `i` works with: its own, or a KV-shared
    /// layer's source's.
    ///
    /// # Panics
    /// If layer `i` is a recurrent layer.
    pub fn attention_kv(&mut self, i: usize) -> AttentionKv<'_> {
        match self.layers[i] {
            LayerState::Shared(source) => AttentionKv::Shared(match &self.layers[source] {
                LayerState::Attention(c) => c,
                _ => unreachable!("KV-sharing sources are attention layers"),
            }),
            _ => AttentionKv::Cache(self.attention_cache(i)),
        }
    }

    /// The own cache of attention layer `i`.
    ///
    /// # Panics
    /// If layer `i` has none (a recurrent or KV-shared layer).
    pub fn attention_cache(&mut self, i: usize) -> &mut LayerCache {
        match &mut self.layers[i] {
            LayerState::Attention(c) => c,
            _ => panic!("cache layout does not match the model: layer {i} has no KV cache"),
        }
    }

    /// The recurrent state of linear-attention layer `i`.
    ///
    /// # Panics
    /// If layer `i` is not recurrent.
    pub fn linear_state(&mut self, i: usize) -> &mut LinearState {
        match &mut self.layers[i] {
            LayerState::Linear(s) => s,
            _ => panic!("cache layout does not match the model: layer {i} has no recurrent state"),
        }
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

    fn linear(&self) -> impl Iterator<Item = &LinearState> {
        self.layers.iter().filter_map(|l| if let LayerState::Linear(s) = l { Some(s) } else { None })
    }

    fn linear_mut(&mut self) -> impl Iterator<Item = &mut LinearState> {
        self.layers.iter_mut().filter_map(|l| if let LayerState::Linear(s) = l { Some(s) } else { None })
    }

    fn attention(&self) -> impl Iterator<Item = &LayerCache> {
        self.layers.iter().filter_map(|l| if let LayerState::Attention(c) = l { Some(c) } else { None })
    }

    fn attention_mut(&mut self) -> impl Iterator<Item = &mut LayerCache> {
        self.layers.iter_mut().filter_map(|l| if let LayerState::Attention(c) = l { Some(c) } else { None })
    }

    /// Whether some layers keep a recurrent state (see [`KvCache::checkpoint`]).
    pub fn has_linear(&self) -> bool {
        self.linear().next().is_some()
    }

    /// Keep at most `n` (at least 1) checkpoints, dropping the oldest but
    /// the first beyond it, or all but the latest for `n = 1` (see
    /// [`KvCache::checkpoint`]).
    pub fn set_max_checkpoints(&mut self, n: usize) {
        self.max_checkpoints = n.max(1);
        while self.checkpoints.len() > self.max_checkpoints {
            self.drop_checkpoint();
        }
    }

    pub fn max_checkpoints(&self) -> usize {
        self.max_checkpoints
    }

    /// Positions of the checkpoints, ascending.
    pub fn checkpoints(&self) -> impl DoubleEndedIterator<Item = usize> + '_ {
        self.checkpoints.iter().map(|c| c.at)
    }

    /// Remember the current position (a message boundary), so that a later
    /// [`KvCache::truncate`] can return here even through recurrent layers,
    /// whose state is copied. Beyond [`KvCache::max_checkpoints`] the
    /// oldest but the first is forgotten: the first marks the end of a
    /// shared prefix (system prompt and tools), the latest the turns most
    /// likely to be resent; a cap of one keeps the latest. No-op at a
    /// position already recorded.
    pub fn checkpoint(&mut self) {
        if self.checkpoints.last().is_some_and(|c| c.at == self.len) {
            return;
        }
        if self.checkpoints.len() >= self.max_checkpoints {
            self.drop_checkpoint();
        }
        let states = Arc::new(self.linear().map(LinearState::snapshot).collect());
        self.checkpoints.push(Checkpoint { at: self.len, states });
    }

    /// [`KvCache::checkpoint`], unless the cap would forget the spared one for it.
    pub fn checkpoint_beside_spared(&mut self) {
        let full = self.checkpoints.len() >= self.max_checkpoints;
        if !full || self.spared != Some(self.checkpoints[self.next_dropped()].at) {
            self.checkpoint();
        }
    }

    /// The checkpoint to forget next: the second, or the first with a cap of
    /// one; the one after it if that is spared and not the latest.
    fn next_dropped(&self) -> usize {
        let i = usize::from(self.max_checkpoints > 1);
        i + usize::from(self.spared == Some(self.checkpoints[i].at) && i + 1 < self.checkpoints.len())
    }

    fn drop_checkpoint(&mut self) {
        self.checkpoints.remove(self.next_dropped());
    }

    /// Have the cap on checkpoints forget others than that at `at`, if any,
    /// until the cache is cut back before it: what follows it may turn out
    /// not to be wanted.
    pub fn spare_checkpoint(&mut self, at: Option<usize>) {
        self.spared = at;
    }

    pub fn spared_checkpoint(&self) -> Option<usize> {
        self.spared
    }

    /// Make the coming forward passes revertible: until [`KvCache::commit`]
    /// or [`KvCache::truncate`], recurrent layers record their inputs, so that
    /// truncating to any position since this one is exact (attention layers
    /// always are; without recurrent layers this is a no-op).
    ///
    /// Recording copies each pass's convolution inputs; the first pass also
    /// writes the recurrent state to a spare slot instead of in place (see
    /// [`LinearState`]).
    pub fn speculate(&mut self) {
        if self.has_linear() {
            self.linear_mut().for_each(LinearState::speculate);
            self.speculation = Some(self.len);
        }
    }

    /// Keep every position and end a [`KvCache::speculate`].
    pub fn commit(&mut self) {
        if self.speculation.take().is_some() {
            self.linear_mut().for_each(LinearState::commit);
        }
    }

    /// The number of positions [`KvCache::truncate`] to `len` would keep.
    pub fn reachable(&self, len: usize) -> usize {
        match self.speculation {
            Some(start) if start <= len => len.min(self.len),
            _ => reachable(self.len, self.has_linear(), self.checkpoints(), len),
        }
    }

    /// Forget positions after `len` (e.g. to reuse a shared prompt prefix) and
    /// return the number of positions kept: `len` for pure attention models
    /// and for positions since [`KvCache::speculate`]; otherwise, with
    /// recurrent layers, the latest checkpoint at or before `len`, else 0.
    /// Checkpoints after the kept positions are forgotten. Ends a running
    /// speculation.
    pub fn truncate(&mut self, len: usize) -> usize {
        if len >= self.len {
            return self.len;
        }
        let keep = self.reachable(len);
        match self.speculation.take() {
            Some(start) if start <= keep => self.linear_mut().for_each(|s| s.rewind(keep - start)),
            _ => self.restore_linear(keep),
        }
        self.checkpoints.retain(|c| c.at <= keep);
        self.spared = self.spared.filter(|&at| at <= keep);
        for layer in &mut self.layers {
            if let LayerState::Attention(c) = layer {
                c.len = c.len.min(keep);
            }
        }
        self.len = keep;
        self.rope_marks.retain(|&(at, _)| at <= keep);
        keep
    }

    /// Return the recurrent layers to the checkpoint at `at`, or to their
    /// empty state without one (no-op without recurrent layers).
    fn restore_linear(&mut self, at: usize) {
        match self.checkpoints.iter().find(|c| c.at == at).map(|c| c.states.clone()) {
            Some(states) => self.linear_mut().zip(states.iter()).for_each(|(s, saved)| s.restore(saved)),
            None => self.linear_mut().for_each(LinearState::reset),
        }
    }

    /// Forget everything, including layers a failed forward pass left ahead
    /// of [`KvCache::len`].
    pub fn clear(&mut self) {
        for layer in &mut self.layers {
            match layer {
                LayerState::Attention(c) => c.len = 0,
                LayerState::Linear(s) => s.reset(),
                LayerState::Shared(_) => {}
            }
        }
        self.len = 0;
        self.checkpoints.clear();
        self.spared = None;
        self.speculation = None;
        self.rope_marks.clear();
    }

    /// Bytes of cached keys, values and indexer keys and of recurrent states: the live
    /// state, the spare slots used while speculating and
    /// [`KvCache::max_checkpoints`] copies.
    pub fn memory_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match l {
                LayerState::Attention(c) => c.keys.bytes() + c.values.bytes() + c.indexer.bytes(),
                LayerState::Linear(s) => (2 + self.max_checkpoints) * s.bytes(),
                LayerState::Shared(_) => 0,
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoints_keep_the_first_and_the_latest() {
        let config = crate::testing::tiny_hybrid_config(20, 64);
        let mut cache = KvCache::new(&config, 1, 64, DType::F32).unwrap();
        cache.set_max_checkpoints(3);
        for _ in 0..5 {
            cache.advance(4);
            cache.checkpoint();
            // Checkpointing twice at one position records it once.
            cache.checkpoint();
        }
        assert_eq!(cache.checkpoints().collect::<Vec<_>>(), [4, 16, 20]);
        assert_eq!([3, 4, 15, 19, 20, 30].map(|n| cache.reachable(n)), [0, 4, 4, 16, 20, 20]);
        assert_eq!(cache.truncate(18), 16);
        assert_eq!(cache.checkpoints().collect::<Vec<_>>(), [4, 16]);
        // Saved states restore the same positions, up to their last checkpoint.
        let saved = cache.save();
        assert_eq!((saved.len(), saved.reachable(10), saved.reachable(40)), (16, 4, 16));
        let mut other = KvCache::new(&config, 1, 64, DType::F32).unwrap();
        assert_eq!(other.restore(&saved, 12).unwrap(), 4);
        assert_eq!((other.len(), other.checkpoints().collect::<Vec<_>>()), (4, vec![4]));
        // A cap of one keeps the checkpoint restored to.
        other.set_max_checkpoints(1);
        assert_eq!(other.restore(&saved, 40).unwrap(), 16);
        assert_eq!(other.checkpoints().collect::<Vec<_>>(), [16]);
        assert!(KvCache::new(&config, 1, 64, DType::F16).unwrap().restore(&saved, 12).is_err());
        cache.clear();
        assert_eq!(cache.checkpoints().count(), 0);
    }

    #[test]
    fn shared_value_caches_save_only_their_keys() {
        let mut config = TransformerConfig::new(20, 32, 2, 2, 2, 64);
        config.mla =
            Some(crate::models::MlaConfig { q_lora_rank: 0, kv_lora_rank: 8, qk_nope_head_dim: 4, qk_rope_head_dim: 4, v_head_dim: 4 });
        let mut cache = KvCache::new(&config, 1, 16, DType::F32).unwrap();
        let rows: Vec<f32> = (0..3 * 12).map(|x| x as f32).collect();
        for i in 0..2 {
            let LayerState::Attention(c) = cache.layer_mut(i) else { unreachable!("MLA layers") };
            c.append(&rows, &rows, 3);
        }
        cache.advance(3);
        cache.checkpoint();
        // MLA latent rows serve as keys and values: saved, written out and read back once.
        let saved = cache.save();
        assert!(saved.shape().shared_values);
        assert_eq!(saved.rows(0..3).len(), 3 * 2 * 12 * 4);
        let mut copy = CacheState::empty(saved.shape().clone());
        copy.push_rows(&saved.rows(0..3), 3, 3).unwrap();
        copy.push_checkpoint(3, &[]).unwrap();
        let mut other = KvCache::new(&config, 1, 16, DType::F32).unwrap();
        assert_eq!(other.restore(&copy, 3).unwrap(), 3);
        assert_eq!(other.save().rows(0..3), saved.rows(0..3));
    }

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

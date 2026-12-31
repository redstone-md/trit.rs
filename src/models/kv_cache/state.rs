//! Copies of a cache prefix taken out of a [`KvCache`] and put back later
//! (prompt caching across requests and server restarts).
//!
//! A [`CacheState`] holds only the positions it saved (not the cache's
//! capacity), keys and values in the cache's own type (only the keys where
//! they are the values too, as MLA's latent rows) and the rows of DSA
//! indexers, and the checkpoints of the recurrent layers, which it shares with the cache it came from.
//! Its parts can be written out as byte blocks ([`CacheState::rows`],
//! [`CacheState::checkpoint_bytes`]) and read back in pieces
//! ([`CacheState::push_rows`], [`CacheState::push_checkpoint`]), so that a
//! file only needs to be read as far as the prefix being restored.

use std::collections::HashSet;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::{reachable, Checkpoint, KvCache, LayerState, Recurrent, Snapshot};
use crate::dtype::{DType, F32_BYTES};
use crate::{bail, Result, TritError};

/// Tensors stored per attention layer: keys, values and indexer rows.
const LAYER_PARTS: usize = 3;

/// What a saved state must agree on with the cache it is restored into.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheShape {
    /// Type of cached keys and values.
    pub dtype: DType,
    pub attention_layers: usize,
    /// Floats of the keys (and of the values) of one position in one layer.
    pub kv_dim: usize,
    /// The same per attention layer when they differ (Gemma 4 hybrids);
    /// empty when every layer has `kv_dim`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kv_dims: Vec<usize>,
    /// The values are the keys (MLA latent rows): only the keys are stored.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub shared_values: bool,
    /// Floats (`f32`) of the DSA indexer rows of one position per attention
    /// layer; empty when no layer has an indexer.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub indexer_dims: Vec<usize>,
    pub linear_layers: usize,
    /// Floats of a recurrent layer's convolution history and of its state.
    pub conv_floats: usize,
    pub state_floats: usize,
    /// Floats of the state of the n-gram embeddings, as those of a recurrent
    /// layer; absent without any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ngram_floats: Option<[usize; 2]>,
}

impl CacheShape {
    /// Bytes of one position in attention layer `l`: of its keys, of its
    /// values (0 when shared) and of its indexer rows.
    fn layer_row_bytes(&self, l: usize) -> [usize; LAYER_PARTS] {
        let size = self.dtype.float_size().expect("KV cache dtype is a float type");
        let keys = self.kv_dims.get(l).copied().unwrap_or(self.kv_dim) * size;
        [keys, if self.shared_values { 0 } else { keys }, self.indexer_dims.get(l).map_or(0, |d| d * F32_BYTES)]
    }

    /// Bytes of one position in all attention layers.
    pub fn row_bytes(&self) -> usize {
        (0..self.attention_layers).flat_map(|l| self.layer_row_bytes(l)).sum()
    }

    /// Bytes of the recurrent states of one checkpoint.
    pub fn checkpoint_bytes(&self) -> usize {
        self.recurrent_floats().flatten().sum::<usize>() * F32_BYTES
    }

    /// Floats of the two parts of every recurrent state in a checkpoint.
    fn recurrent_floats(&self) -> impl Iterator<Item = [usize; 2]> {
        std::iter::repeat_n([self.conv_floats, self.state_floats], self.linear_layers).chain(self.ngram_floats)
    }

    /// Whether the cache keeps states that only checkpoints can return to.
    fn is_recurrent(&self) -> bool {
        self.recurrent_floats().next().is_some()
    }

    /// Bytes of a saved state of `len` positions with `checkpoints` checkpoints.
    fn state_bytes(&self, len: usize, checkpoints: usize) -> usize {
        len * self.row_bytes() + checkpoints * self.checkpoint_bytes()
    }
}

/// The positions of a saved state, without its data.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateLayout {
    pub shape: CacheShape,
    pub len: usize,
    /// Ascending checkpoint positions.
    pub checkpoints: Vec<usize>,
    /// Rotary marks (see [`KvCache::set_position`]).
    pub rope_marks: Vec<(usize, usize)>,
}

impl StateLayout {
    /// Positions of a cache restored from the state to at most `len` ([`KvCache::restore`]).
    pub fn reachable(&self, len: usize) -> usize {
        reachable(self.len, self.shape.is_recurrent(), self.checkpoints.iter().copied(), len)
    }
}

/// A saved prefix of a [`KvCache`] (see [`KvCache::save`]).
#[derive(Clone)]
pub struct CacheState {
    shape: CacheShape,
    len: usize,
    /// Per attention layer: keys, values and indexer rows of the `len`
    /// positions as stored, `[len, …]` each (see [`CacheShape::layer_row_bytes`]).
    layers: Vec<[Vec<u8>; LAYER_PARTS]>,
    checkpoints: Vec<Checkpoint>,
    rope_marks: Vec<(usize, usize)>,
}

impl CacheState {
    /// A state of `shape` without positions, to be filled with
    /// [`CacheState::push_rows`] and [`CacheState::push_checkpoint`].
    pub fn empty(shape: CacheShape) -> Self {
        let layers = vec![Default::default(); shape.attention_layers];
        Self { shape, len: 0, layers, checkpoints: Vec::new(), rope_marks: Vec::new() }
    }

    pub fn shape(&self) -> &CacheShape {
        &self.shape
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn layout(&self) -> StateLayout {
        StateLayout {
            shape: self.shape.clone(),
            len: self.len,
            checkpoints: self.checkpoints.iter().map(|c| c.at).collect(),
            rope_marks: self.rope_marks.clone(),
        }
    }

    /// Positions of a cache restored from this state to at most `len`.
    pub fn reachable(&self, len: usize) -> usize {
        reachable(self.len, self.shape.is_recurrent(), self.checkpoints.iter().map(|c| c.at), len)
    }

    /// Bytes held: the positions, and the checkpoints not in `seen`
    /// (checkpoints are shared between states; `seen` collects them).
    pub fn bytes(&self, seen: &mut HashSet<usize>) -> usize {
        let checkpoints = self.checkpoints.iter().filter(|c| seen.insert(Arc::as_ptr(&c.states) as usize)).count();
        self.shape.state_bytes(self.len, checkpoints)
    }

    /// The positions `range`: for every attention layer its keys, then its
    /// values unless shared and its indexer rows if any, `[range.len(), …]` each.
    pub fn rows(&self, range: std::ops::Range<usize>) -> Vec<u8> {
        let mut out = Vec::with_capacity(range.len() * self.shape.row_bytes());
        for (l, parts) in self.layers.iter().enumerate() {
            for (part, row) in parts.iter().zip(self.shape.layer_row_bytes(l)) {
                out.extend_from_slice(&part[range.start * row..range.end * row]);
            }
        }
        out
    }

    /// Append the first `take` of `count` positions laid out as by [`CacheState::rows`].
    pub fn push_rows(&mut self, bytes: &[u8], count: usize, take: usize) -> Result<()> {
        if bytes.len() != count * self.shape.row_bytes() || take > count {
            bail!(Format, "{} bytes do not hold {count} cached positions", bytes.len());
        }
        let mut at = 0;
        for (l, parts) in self.layers.iter_mut().enumerate() {
            for (part, row) in parts.iter_mut().zip(self.shape.layer_row_bytes(l)) {
                part.extend_from_slice(&bytes[at..at + take * row]);
                at += count * row;
            }
        }
        self.len += take;
        Ok(())
    }

    /// Bytes of the recurrent states of checkpoint `i`: per recurrent layer
    /// its convolution history, then its state, and those of the n-gram
    /// embeddings (`f32`, little-endian).
    pub fn checkpoint_bytes(&self, i: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.shape.checkpoint_bytes());
        for s in self.checkpoints[i].states.iter() {
            out.extend(DType::F32.encode_f32(&s.conv).expect("f32"));
            out.extend(DType::F32.encode_f32(&s.recurrent).expect("f32"));
        }
        out
    }

    /// Add the checkpoint at position `at` (after the earlier ones and
    /// within the positions pushed) from bytes laid out as by
    /// [`CacheState::checkpoint_bytes`].
    pub fn push_checkpoint(&mut self, at: usize, bytes: &[u8]) -> Result<()> {
        let s = &self.shape;
        if bytes.len() != s.checkpoint_bytes() || at > self.len || self.checkpoints.last().is_some_and(|c| c.at >= at) {
            bail!(Format, "checkpoint at {at} does not fit the saved state");
        }
        let floats = DType::F32.decode_f32(bytes)?;
        let mut rest = floats.as_slice();
        let mut take = |n: usize| rest.split_off(..n).expect("checked above").to_vec();
        let states = s.recurrent_floats().map(|[conv, state]| Snapshot { conv: take(conv), recurrent: take(state) }).collect();
        self.checkpoints.push(Checkpoint { at, states: Arc::new(states) });
        Ok(())
    }

    /// Positions of the checkpoints, ascending.
    pub fn checkpoints(&self) -> impl Iterator<Item = usize> + '_ {
        self.checkpoints.iter().map(|c| c.at)
    }

    pub fn set_rope_marks(&mut self, marks: Vec<(usize, usize)>) {
        self.rope_marks = marks;
    }
}

impl KvCache {
    /// The shape saved states of this cache have. Only single-sequence
    /// caches can be saved.
    pub fn shape(&self) -> CacheShape {
        let mut shape = CacheShape {
            dtype: self.dtype,
            attention_layers: 0,
            kv_dim: 0,
            kv_dims: Vec::new(),
            shared_values: false,
            indexer_dims: Vec::new(),
            linear_layers: 0,
            conv_floats: 0,
            state_floats: 0,
            ngram_floats: self.ngrams.as_ref().map(Recurrent::floats),
        };
        for layer in &self.layers {
            match layer {
                LayerState::Attention(c) => {
                    assert_eq!(c.batch, 1, "only single-sequence caches are saved");
                    shape.attention_layers += 1;
                    shape.kv_dim = c.kv_dim;
                    shape.kv_dims.push(c.kv_dim);
                    shape.shared_values = c.shared();
                    shape.indexer_dims.push(c.indexer_dim);
                }
                LayerState::Linear(s) => {
                    assert_eq!(s.batch, 1, "only single-sequence caches are saved");
                    shape.linear_layers += 1;
                    [shape.conv_floats, shape.state_floats] = s.floats();
                }
                // KV-shared layers store nothing of their own.
                LayerState::Shared(_) => {}
            }
        }
        if shape.kv_dims.iter().all(|&d| d == shape.kv_dim) {
            shape.kv_dims.clear();
        }
        if shape.indexer_dims.iter().all(|&d| d == 0) {
            shape.indexer_dims.clear();
        }
        shape
    }

    /// Positions [`KvCache::save`] copies: those up to the latest checkpoint.
    pub fn saved_len(&self) -> usize {
        self.checkpoints.last().map_or(0, |c| c.at)
    }

    /// Bytes of the state [`KvCache::save`] returns, its checkpoints included
    /// (as [`CacheState::bytes`] counts them unshared), without copying it.
    pub fn saved_bytes(&self) -> usize {
        self.shape().state_bytes(self.saved_len(), self.checkpoints.len())
    }

    /// Copy of the prefix up to the latest checkpoint (empty without one):
    /// the positions a later request can return to whatever came after.
    /// The checkpoints' recurrent states are shared, not copied.
    pub fn save(&self) -> CacheState {
        let len = self.saved_len();
        let mut state = CacheState::empty(self.shape());
        for (i, c) in self.attention().enumerate() {
            let values = if c.shared() { Vec::new() } else { c.values.raw(0..len * c.kv_dim) };
            state.layers[i] = [c.keys.raw(0..len * c.kv_dim), values, c.indexer.raw(0..len * c.indexer_dim)];
        }
        state.len = len;
        state.checkpoints = self.checkpoints.clone();
        state.rope_marks = self.rope_marks.iter().copied().filter(|&(at, _)| at <= len).collect();
        state
    }

    /// Replace the contents with the longest prefix of at most `len`
    /// positions `state` can restore ([`CacheState::reachable`]) and return
    /// its length. Fails when the state is of another shape or too long.
    pub fn restore(&mut self, state: &CacheState, len: usize) -> Result<usize> {
        if state.shape != self.shape() {
            return Err(TritError::config(format!("the saved cache {:?} does not fit this one {:?}", state.shape, self.shape())));
        }
        let keep = state.reachable(len);
        if keep > self.capacity {
            bail!(Config, "the saved prefix of {keep} positions exceeds the context of {}", self.capacity);
        }
        self.clear();
        for (i, c) in self.attention_mut().enumerate() {
            let parts = state.layers[i].iter().zip(state.shape.layer_row_bytes(i));
            for (store, (part, row)) in [&mut c.keys, &mut c.values, &mut c.indexer].into_iter().zip(parts) {
                store.write_raw(0, &part[..keep * row]);
            }
            c.len = keep;
        }
        self.checkpoints = state.checkpoints.iter().filter(|c| c.at <= keep).cloned().collect();
        self.set_max_checkpoints(self.max_checkpoints);
        self.restore_linear(keep);
        self.len = keep;
        self.rope_marks = state.rope_marks.iter().copied().filter(|&(at, _)| at <= keep).collect();
        Ok(keep)
    }
}

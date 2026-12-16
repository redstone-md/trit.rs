//! Copies of a cache prefix taken out of a [`KvCache`] and put back later
//! (prompt caching across requests and server restarts).
//!
//! A [`CacheState`] holds only the positions it saved (not the cache's
//! capacity), keys and values in the cache's own type (only the keys where
//! they are the values too, as MLA's latent rows), and the checkpoints
//! of the recurrent layers, which it shares with the cache it came from.
//! Its parts can be written out as byte blocks ([`CacheState::rows`],
//! [`CacheState::checkpoint_bytes`]) and read back in pieces
//! ([`CacheState::push_rows`], [`CacheState::push_checkpoint`]), so that a
//! file only needs to be read as far as the prefix being restored.

use std::collections::HashSet;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::{reachable, Checkpoint, KvCache, LayerState, Snapshot};
use crate::dtype::{DType, F32_BYTES};
use crate::{bail, Result, TritError};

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
    pub linear_layers: usize,
    /// Floats of a recurrent layer's convolution history and of its state.
    pub conv_floats: usize,
    pub state_floats: usize,
}

impl CacheShape {
    /// Bytes of the keys (or of the values) of one position in attention layer `l`.
    fn layer_row_bytes(&self, l: usize) -> usize {
        self.kv_dims.get(l).copied().unwrap_or(self.kv_dim) * self.dtype.float_size().expect("KV cache dtype is a float type")
    }

    /// Tensors stored per attention layer: the keys, and the values unless shared.
    fn tensors_per_layer(&self) -> usize {
        if self.shared_values {
            1
        } else {
            2
        }
    }

    /// Bytes of the keys and values of one position in all attention layers.
    pub fn row_bytes(&self) -> usize {
        self.tensors_per_layer() * (0..self.attention_layers).map(|l| self.layer_row_bytes(l)).sum::<usize>()
    }

    /// Bytes of the recurrent states of one checkpoint.
    pub fn checkpoint_bytes(&self) -> usize {
        self.linear_layers * (self.conv_floats + self.state_floats) * F32_BYTES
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
        reachable(self.len, self.shape.linear_layers > 0, self.checkpoints.iter().copied(), len)
    }
}

/// A saved prefix of a [`KvCache`] (see [`KvCache::save`]).
#[derive(Clone)]
pub struct CacheState {
    shape: CacheShape,
    len: usize,
    /// Per attention layer: keys and values of the `len` positions, `[len, kv_dim]` as stored.
    keys: Vec<Vec<u8>>,
    values: Vec<Vec<u8>>,
    checkpoints: Vec<Checkpoint>,
    rope_marks: Vec<(usize, usize)>,
}

impl CacheState {
    /// A state of `shape` without positions, to be filled with
    /// [`CacheState::push_rows`] and [`CacheState::push_checkpoint`].
    pub fn empty(shape: CacheShape) -> Self {
        let n = shape.attention_layers;
        Self { shape, len: 0, keys: vec![Vec::new(); n], values: vec![Vec::new(); n], checkpoints: Vec::new(), rope_marks: Vec::new() }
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
        reachable(self.len, self.shape.linear_layers > 0, self.checkpoints.iter().map(|c| c.at), len)
    }

    /// Bytes held: keys and values, and the checkpoints not in `seen`
    /// (checkpoints are shared between states; `seen` collects them).
    pub fn bytes(&self, seen: &mut HashSet<usize>) -> usize {
        let checkpoints = self.checkpoints.iter().filter(|c| seen.insert(Arc::as_ptr(&c.states) as usize)).count();
        self.shape.state_bytes(self.len, checkpoints)
    }

    /// Keys and values of the positions `range`: for every attention layer
    /// its keys, then its values unless shared, `[range.len(), kv_dim]` each.
    pub fn rows(&self, range: std::ops::Range<usize>) -> Vec<u8> {
        let mut out = Vec::with_capacity(range.len() * self.shape.row_bytes());
        for (l, (k, v)) in self.keys.iter().zip(&self.values).enumerate() {
            let row = self.shape.layer_row_bytes(l);
            out.extend_from_slice(&k[range.start * row..range.end * row]);
            if !self.shape.shared_values {
                out.extend_from_slice(&v[range.start * row..range.end * row]);
            }
        }
        out
    }

    /// Append the first `take` of `count` positions laid out as by [`CacheState::rows`].
    pub fn push_rows(&mut self, bytes: &[u8], count: usize, take: usize) -> Result<()> {
        if bytes.len() != count * self.shape.row_bytes() || take > count {
            bail!(Format, "{} bytes do not hold {count} cached positions", bytes.len());
        }
        let (per, mut at) = (self.shape.tensors_per_layer(), 0);
        for l in 0..per * self.shape.attention_layers {
            let row = self.shape.layer_row_bytes(l / per);
            let dst = if l % per == 0 { &mut self.keys[l / per] } else { &mut self.values[l / per] };
            dst.extend_from_slice(&bytes[at..at + take * row]);
            at += count * row;
        }
        self.len += take;
        Ok(())
    }

    /// Bytes of the recurrent states of checkpoint `i`: per recurrent layer
    /// its convolution history, then its state (`f32`, little-endian).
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
        let states = floats
            .chunks_exact((s.conv_floats + s.state_floats).max(1))
            .take(s.linear_layers)
            .map(|layer| Snapshot { conv: layer[..s.conv_floats].to_vec(), recurrent: layer[s.conv_floats..].to_vec() })
            .collect();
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
            linear_layers: 0,
            conv_floats: 0,
            state_floats: 0,
        };
        for layer in &self.layers {
            match layer {
                LayerState::Attention(c) => {
                    assert_eq!(c.batch, 1, "only single-sequence caches are saved");
                    shape.attention_layers += 1;
                    shape.kv_dim = c.kv_dim;
                    shape.kv_dims.push(c.kv_dim);
                    shape.shared_values = c.shared();
                }
                LayerState::Linear(s) => {
                    assert_eq!(s.batch, 1, "only single-sequence caches are saved");
                    shape.linear_layers += 1;
                    (shape.conv_floats, shape.state_floats) = (s.conv.len(), s.floats() - s.conv.len());
                }
                // KV-shared layers store nothing of their own.
                LayerState::Shared(_) => {}
            }
        }
        if shape.kv_dims.iter().all(|&d| d == shape.kv_dim) {
            shape.kv_dims.clear();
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
            state.keys[i] = c.keys.raw(0..len * c.kv_dim);
            if !c.shared() {
                state.values[i] = c.values.raw(0..len * c.kv_dim);
            }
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
            let n = keep * state.shape.layer_row_bytes(i);
            c.keys.write_raw(0, &state.keys[i][..n]);
            if !c.shared() {
                c.values.write_raw(0, &state.values[i][..n]);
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

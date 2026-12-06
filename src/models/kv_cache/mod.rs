//! Key/value cache for autoregressive decoding.
//!
//! Keys and values are stored in `f32`, `f16` or `bf16`. At long contexts the
//! cache is read in full for every generated token and outweighs the ternary
//! weights, so 16-bit storage (the default on CPUs with F16C, as in
//! llama.cpp) halves both its memory and the attention's memory traffic.

mod state;

use std::sync::Arc;

pub use state::{CacheShape, CacheState, StateLayout};

use super::config::{LayerAttention, LinearAttentionConfig, TransformerConfig};
use super::deltanet::scan_head;
use crate::dtype::{DType, Half};
use crate::kernels::attention::{self, AttentionShape, HalfBuffer};
use crate::kernels::{half, pool};
use crate::{bail, Result};

/// Element storage of one cached tensor.
enum Store {
    F32(Vec<f32>),
    Half(Vec<u8>, Half),
}

impl Store {
    /// Elements the store was allocated for (0 for the shared-keys MLA values).
    fn len(&self) -> usize {
        match self {
            Self::F32(data) => data.len(),
            Self::Half(data, half) => data.len() / half.dtype().float_size().unwrap_or(2).max(1),
        }
    }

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

    /// Little-endian bytes of elements `range` (as stored).
    fn raw(&self, range: std::ops::Range<usize>) -> Vec<u8> {
        match self {
            Self::F32(data) => DType::F32.encode_f32(&data[range]).expect("a float type"),
            Self::Half(data, half) => {
                let size = half.dtype().float_size().expect("16-bit");
                data[range.start * size..range.end * size].to_vec()
            }
        }
    }

    /// Overwrite elements from `at` on with little-endian `bytes` of the stored type.
    fn write_raw(&mut self, at: usize, bytes: &[u8]) {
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
    keys: Store,
    values: Store,
    /// DSA indexer keys `[batch, capacity, indexer_dim]`, always f32: the
    /// top-k selection is discrete, so the keys must not be quantized less
    /// exactly than the reference (unlike the attention operands themselves).
    indexer: Store,
    len: usize,
    capacity: usize,
    batch: usize,
    kv_dim: usize,
    indexer_dim: usize,
}

impl LayerCache {
    fn new(batch: usize, capacity: usize, kv_dim: usize, dtype: DType) -> Self {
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
    fn new_shared(batch: usize, capacity: usize, kv_dim: usize, dtype: DType, indexer_dim: usize) -> Self {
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

    fn shared(&self) -> bool {
        self.values.len() == 0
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
        let values = if self.shared() { &self.keys } else { &self.values };
        match (&self.keys, values) {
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
        let values = if self.shared() { &self.keys } else { &self.values };
        match (&self.keys, values) {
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
///
/// Every value head has two state slots. Normally the recurrence updates the
/// live slot in place. After [`LinearState::speculate`] the first pass writes
/// into the other slot instead (reading the starting state from the live
/// slot at its first step, so the slot is not copied), leaving the starting
/// state untouched, and
/// every pass records its per-position inputs (raw and convolved `q`, `k`,
/// `v`, and the gates): [`LinearState::rewind`] then returns exactly to any
/// position since by replaying the kept positions' recurrence from the
/// starting state, without running any projection again. Keeping a whole
/// speculation costs nothing but the recording; the spare slots are only
/// touched (and only take memory) while speculating.
pub struct LinearState {
    /// The last `conv_kernel - 1` convolution inputs, `[batch, conv_dim, kernel - 1]`.
    pub conv: Vec<f32>,
    /// `[batch, value_heads, 2, key_dim, value_dim]`: two state slots per head.
    slots: Vec<f32>,
    /// Slot holding the current state.
    live: usize,
    trail: Trail,
    cfg: LinearAttentionConfig,
    batch: usize,
}

/// Inputs of the positions processed since [`LinearState::speculate`]
/// (the buffers are reused by later speculations).
#[derive(Default)]
struct Trail {
    /// Slot holding the state where the trail starts; `None` when not recording.
    base: Option<usize>,
    /// Convolution history where the trail starts.
    conv: Vec<f32>,
    /// Per batch entry: raw convolution inputs `[n, conv_dim]`.
    inputs: Vec<Vec<f32>>,
    /// Per batch entry: convolved inputs `[n, conv_dim]`.
    mixed: Vec<Vec<f32>>,
    /// Per batch entry: `(decay, beta)` gates `[n, value_heads]`.
    gates: Vec<Vec<(f32, f32)>>,
}

/// Copy of the current state of a [`LinearState`] (see [`KvCache::checkpoint`]).
struct Snapshot {
    conv: Vec<f32>,
    /// `[batch, value_heads, key_dim, value_dim]`.
    recurrent: Vec<f32>,
}

impl LinearState {
    /// Empty state of `batch` sequences.
    pub fn for_config(batch: usize, cfg: &LinearAttentionConfig) -> Self {
        Self {
            conv: vec![0.0; batch * cfg.conv_dim() * (cfg.conv_kernel - 1)],
            // Zeroed allocations stay virtual until written.
            slots: vec![0.0; 2 * batch * cfg.value_heads * Self::head_len(cfg)],
            live: 0,
            trail: Trail::default(),
            cfg: *cfg,
            batch,
        }
    }

    fn head_len(cfg: &LinearAttentionConfig) -> usize {
        cfg.key_dim * cfg.value_dim
    }

    /// Range of slot `slot` of head `head` (counting the heads of all batch entries).
    fn slot_range(&self, head: usize, slot: usize) -> std::ops::Range<usize> {
        let n = Self::head_len(&self.cfg);
        (2 * head + slot) * n..(2 * head + slot + 1) * n
    }

    /// Both slots of every head of batch entry `b`, `[value_heads, 2, key_dim, value_dim]`.
    pub(super) fn slots_mut(&mut self, b: usize) -> &mut [f32] {
        let n = 2 * self.cfg.value_heads * Self::head_len(&self.cfg);
        &mut self.slots[b * n..(b + 1) * n]
    }

    /// Convolution history of batch entry `b`, `[conv_dim, kernel - 1]`.
    pub(super) fn conv_mut(&mut self, b: usize) -> &mut [f32] {
        let n = self.cfg.conv_dim() * (self.cfg.conv_kernel - 1);
        &mut self.conv[b * n..(b + 1) * n]
    }

    /// The current `[key_dim, value_dim]` state of value head `head` of batch entry `b`.
    pub fn recurrent(&self, b: usize, head: usize) -> &[f32] {
        &self.slots[self.slot_range(b * self.cfg.value_heads + head, self.live)]
    }

    /// Start a pass: the slots it reads from and writes to (see
    /// [`LinearState::work_slot`]); the latter holds the state afterwards.
    pub(super) fn begin_pass(&mut self) -> (usize, usize) {
        let from = self.live;
        // The first pass of a speculation keeps the state it started from.
        self.live = if self.trail.base == Some(from) { 1 - from } else { from };
        (from, self.live)
    }

    /// The slot of one head (`slots`: both of its slots) that a pass from
    /// slot `from` to slot `to` updates, and the slot holding the state of
    /// `from` when it is the other one: the scan reads it from there at its
    /// first step (see [`super::deltanet::scan_head`]) instead of copying it.
    pub(super) fn work_slot(slots: &mut [f32], from: usize, to: usize) -> (&mut [f32], Option<&[f32]>) {
        let (first, second) = slots.split_at_mut(slots.len() / 2);
        match (from, to) {
            (0, 1) => (second, Some(first)),
            (1, 0) => (first, Some(second)),
            (_, 0) => (first, None),
            _ => (second, None),
        }
    }

    /// Record the inputs of the positions a pass processed for batch entry `b`
    /// (no-op unless speculating).
    pub(super) fn record(&mut self, b: usize, inputs: &[f32], mixed: &[f32], gates: &[(f32, f32)]) {
        if self.trail.base.is_some() {
            self.trail.inputs[b].extend_from_slice(inputs);
            self.trail.mixed[b].extend_from_slice(mixed);
            self.trail.gates[b].extend_from_slice(gates);
        }
    }

    /// Make the coming passes revertible with [`LinearState::rewind`],
    /// keeping everything processed so far.
    pub fn speculate(&mut self) {
        let t = &mut self.trail;
        t.base = Some(self.live);
        t.conv.clone_from(&self.conv);
        t.inputs.resize_with(self.batch, Vec::new);
        t.mixed.resize_with(self.batch, Vec::new);
        t.gates.resize_with(self.batch, Vec::new);
        t.inputs.iter_mut().chain(&mut t.mixed).for_each(Vec::clear);
        t.gates.iter_mut().for_each(Vec::clear);
    }

    /// Positions processed since [`LinearState::speculate`], if speculating.
    pub fn speculated(&self) -> Option<usize> {
        self.trail.base.map(|_| self.trail.gates.first().map_or(0, |g| g.len() / self.cfg.value_heads))
    }

    /// Keep everything processed and stop recording.
    pub fn commit(&mut self) {
        self.trail.base = None;
    }

    /// Keep the first `keep` positions processed since
    /// [`LinearState::speculate`] and stop recording: the state where the
    /// speculation started is advanced by their recorded inputs.
    ///
    /// # Panics
    /// When not speculating, or if `keep` exceeds the positions processed since.
    pub fn rewind(&mut self, keep: usize) {
        let recorded = self.speculated().expect("rewinding without a speculation");
        assert!(keep <= recorded, "rewinding to {keep} of {recorded} speculated positions");
        let base = self.trail.base.take().expect("speculating");
        if keep == recorded {
            return;
        }
        let c = self.cfg;
        let (dim, hist) = (c.conv_dim(), c.conv_kernel - 1);
        for b in 0..self.batch {
            let (mixed, gates) = (&self.trail.mixed[b][..keep * dim], &self.trail.gates[b][..keep * c.value_heads]);
            let n = 2 * c.value_heads * Self::head_len(&c);
            pool::for_each_chunk(&mut self.slots[b * n..(b + 1) * n], 2 * Self::head_len(&c), |h, s| {
                scan_head(&c, h, mixed, gates, keep, Self::work_slot(s, base, base), None)
            });
            // The convolution history: the last `kernel - 1` inputs of the
            // starting history followed by the kept inputs.
            let (inputs, start) = (&self.trail.inputs[b], &self.trail.conv[b * dim * hist..(b + 1) * dim * hist]);
            let history = &mut self.conv[b * dim * hist..(b + 1) * dim * hist];
            for ch in 0..dim {
                for j in 0..hist {
                    let p = keep + j;
                    history[ch * hist + j] = if p < hist { start[ch * hist + p] } else { inputs[(p - hist) * dim + ch] };
                }
            }
        }
        self.live = base;
    }

    fn snapshot(&self) -> Snapshot {
        let heads = self.batch * self.cfg.value_heads;
        let recurrent = (0..heads).flat_map(|h| &self.slots[self.slot_range(h, self.live)]).copied().collect();
        Snapshot { conv: self.conv.clone(), recurrent }
    }

    fn restore(&mut self, saved: &Snapshot) {
        for (h, s) in saved.recurrent.chunks(Self::head_len(&self.cfg)).enumerate() {
            let range = self.slot_range(h, self.live);
            self.slots[range].copy_from_slice(s);
        }
        self.conv.copy_from_slice(&saved.conv);
        self.commit();
    }

    fn reset(&mut self) {
        self.conv.fill(0.0);
        for h in 0..self.batch * self.cfg.value_heads {
            let range = self.slot_range(h, self.live);
            self.slots[range].fill(0.0);
        }
        self.commit();
    }

    /// Bytes of one copy of the state.
    fn bytes(&self) -> usize {
        self.floats() * crate::dtype::F32_BYTES
    }

    /// Floats of one copy of the state.
    fn floats(&self) -> usize {
        self.conv.len() + self.slots.len() / 2
    }
}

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
                (LayerAttention::Linear, Some(l)) => LayerState::Linear(LinearState::for_config(batch, l)),
                // MLA rows are their own values: the compressed latent serves both
                // sides of the attention, so the values store is not allocated.
                _ if config.mla.is_some() => LayerState::Attention(LayerCache::new_shared(
                    batch,
                    capacity,
                    config.layer_kv_dim(i),
                    dtype,
                    config.indexer.map_or(0, |idx| if config.indexer_full(i) { idx.head_dim } else { 0 }),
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

    /// Forget the second checkpoint, or the first with a cap of one.
    fn drop_checkpoint(&mut self) {
        self.checkpoints.remove(usize::from(self.max_checkpoints > 1));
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
            }
        }
        self.len = 0;
        self.checkpoints.clear();
        self.speculation = None;
        self.rope_marks.clear();
    }

    /// Bytes of cached keys and values and of recurrent states: the live
    /// state, the spare slots used while speculating and
    /// [`KvCache::max_checkpoints`] copies.
    pub fn memory_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match l {
                LayerState::Attention(c) => c.keys.bytes() + c.values.bytes(),
                LayerState::Linear(s) => (2 + self.max_checkpoints) * s.bytes(),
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

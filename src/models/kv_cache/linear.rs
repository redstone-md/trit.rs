//! Recurrent state of the Gated DeltaNet (linear-attention) layers.

use crate::kernels::pool;
use crate::models::config::LinearAttentionConfig;
use crate::models::deltanet::scan_head;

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
    pub(super) batch: usize,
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

/// Copy of the current state of a [`LinearState`] (see [`super::KvCache::checkpoint`]).
pub(super) struct Snapshot {
    pub(super) conv: Vec<f32>,
    /// `[batch, value_heads, key_dim, value_dim]`.
    pub(super) recurrent: Vec<f32>,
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
    pub(in crate::models) fn slots_mut(&mut self, b: usize) -> &mut [f32] {
        let n = 2 * self.cfg.value_heads * Self::head_len(&self.cfg);
        &mut self.slots[b * n..(b + 1) * n]
    }

    /// Convolution history of batch entry `b`, `[conv_dim, kernel - 1]`.
    pub(in crate::models) fn conv_mut(&mut self, b: usize) -> &mut [f32] {
        let n = self.cfg.conv_dim() * (self.cfg.conv_kernel - 1);
        &mut self.conv[b * n..(b + 1) * n]
    }

    /// The current `[key_dim, value_dim]` state of value head `head` of batch entry `b`.
    pub fn recurrent(&self, b: usize, head: usize) -> &[f32] {
        &self.slots[self.slot_range(b * self.cfg.value_heads + head, self.live)]
    }

    /// Start a pass: the slots it reads from and writes to (see
    /// [`LinearState::work_slot`]); the latter holds the state afterwards.
    pub(in crate::models) fn begin_pass(&mut self) -> (usize, usize) {
        let from = self.live;
        // The first pass of a speculation keeps the state it started from.
        self.live = if self.trail.base == Some(from) { 1 - from } else { from };
        (from, self.live)
    }

    /// The slot of one head (`slots`: both of its slots) that a pass from
    /// slot `from` to slot `to` updates, and the slot holding the state of
    /// `from` when it is the other one: the scan reads it from there at its
    /// first step (see [`crate::models::deltanet::scan_head`]) instead of copying it.
    pub(in crate::models) fn work_slot(slots: &mut [f32], from: usize, to: usize) -> (&mut [f32], Option<&[f32]>) {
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
    pub(in crate::models) fn record(&mut self, b: usize, inputs: &[f32], mixed: &[f32], gates: &[(f32, f32)]) {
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

    pub(super) fn snapshot(&self) -> Snapshot {
        let heads = self.batch * self.cfg.value_heads;
        let recurrent = (0..heads).flat_map(|h| &self.slots[self.slot_range(h, self.live)]).copied().collect();
        Snapshot { conv: self.conv.clone(), recurrent }
    }

    pub(super) fn restore(&mut self, saved: &Snapshot) {
        for (h, s) in saved.recurrent.chunks(Self::head_len(&self.cfg)).enumerate() {
            let range = self.slot_range(h, self.live);
            self.slots[range].copy_from_slice(s);
        }
        self.conv.copy_from_slice(&saved.conv);
        self.commit();
    }

    pub(super) fn reset(&mut self) {
        self.conv.fill(0.0);
        for h in 0..self.batch * self.cfg.value_heads {
            let range = self.slot_range(h, self.live);
            self.slots[range].fill(0.0);
        }
        self.commit();
    }

    /// Bytes of one copy of the state.
    pub(super) fn bytes(&self) -> usize {
        self.floats() * crate::dtype::F32_BYTES
    }

    /// Floats of one copy of the state.
    pub(super) fn floats(&self) -> usize {
        self.conv.len() + self.slots.len() / 2
    }
}

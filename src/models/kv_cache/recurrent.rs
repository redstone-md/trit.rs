//! What the states that cannot be cut back to an earlier position share.

/// Copy of a recurrent state (see [`super::KvCache::checkpoint`]).
pub(super) struct Snapshot {
    /// History of a convolution.
    pub(super) conv: Vec<f32>,
    /// The rest: `[batch, value_heads, key_dim, value_dim]` of a delta-rule
    /// layer, the latest token ids of n-gram embeddings.
    pub(super) recurrent: Vec<f32>,
}

/// A state that every position changes.
pub(super) trait Recurrent {
    /// Make the coming passes revertible with [`Recurrent::rewind`], keeping
    /// everything processed so far.
    fn speculate(&mut self);

    /// Keep everything processed and stop recording.
    fn commit(&mut self);

    /// Keep the first `keep` positions processed since
    /// [`Recurrent::speculate`] and stop recording.
    ///
    /// # Panics
    /// When not speculating, or if `keep` exceeds the positions processed since.
    fn rewind(&mut self, keep: usize);

    fn snapshot(&self) -> Snapshot;

    /// Return to `saved`, ending a speculation.
    fn restore(&mut self, saved: &Snapshot);

    /// Return to the state before the first position, ending a speculation.
    fn reset(&mut self);

    /// Floats of the two parts of a [`Snapshot`].
    fn floats(&self) -> [usize; 2];

    /// Bytes of one copy of the state.
    fn bytes(&self) -> usize {
        self.floats().iter().sum::<usize>() * crate::dtype::F32_BYTES
    }
}

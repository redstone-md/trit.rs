//! State of the layer that adds hashed n-gram embeddings (Qwen4).

use super::recurrent::{Recurrent, Snapshot};
use crate::models::config::NgramConfig;

/// The tokens and the convolution inputs that the embeddings of the next
/// position depend on, per sequence.
///
/// Both are logs that every pass appends to and only the last entries of
/// matter. While speculating nothing is dropped from their start, so that any
/// position since can be returned to by cutting their ends.
pub struct NgramState {
    /// `[at least context]` per sequence.
    tokens: Vec<Vec<u32>>,
    /// `[at least history, width]` per sequence.
    inputs: Vec<Vec<f32>>,
    /// Earlier tokens and convolution inputs that a position needs.
    context: usize,
    history: usize,
    /// Width of all residual streams.
    width: usize,
    /// Token before the first.
    boundary: u32,
    /// Positions processed since the speculation started, while it runs.
    speculated: Option<usize>,
}

impl NgramState {
    /// The state before the first token of `batch` sequences.
    pub fn new(batch: usize, cfg: &NgramConfig, width: usize) -> Self {
        let mut state = Self {
            tokens: vec![Vec::new(); batch],
            inputs: vec![Vec::new(); batch],
            context: cfg.context(),
            history: cfg.history(),
            width,
            boundary: cfg.boundary,
            speculated: None,
        };
        state.reset();
        state
    }

    /// Append the `tokens` of a pass to those of sequence `b` and return
    /// them after the ones their n-grams reach back to.
    pub(in crate::models) fn extend_tokens(&mut self, b: usize, tokens: &[u32]) -> &[u32] {
        let log = &mut self.tokens[b];
        log.extend_from_slice(tokens);
        &log[log.len() - tokens.len() - self.context..]
    }

    /// Append the convolution inputs `[t, width]` of a pass to those of
    /// sequence `b` and return them after the ones the convolution reaches back to.
    pub(in crate::models) fn extend_inputs(&mut self, b: usize, inputs: &[f32]) -> &[f32] {
        let log = &mut self.inputs[b];
        log.extend_from_slice(inputs);
        &log[log.len() - inputs.len() - self.history * self.width..]
    }

    /// End a pass over `t` positions.
    pub(in crate::models) fn advance(&mut self, t: usize) {
        match &mut self.speculated {
            Some(n) => *n += t,
            None => self.trim(),
        }
    }

    /// Drop what no later position needs.
    fn trim(&mut self) {
        let (context, history) = (self.context, self.history * self.width);
        self.tokens.iter_mut().for_each(|log| drop(log.drain(..log.len() - context)));
        self.inputs.iter_mut().for_each(|log| drop(log.drain(..log.len() - history)));
    }
}

impl Recurrent for NgramState {
    fn speculate(&mut self) {
        self.trim();
        self.speculated = Some(0);
    }

    fn commit(&mut self) {
        self.speculated = None;
        self.trim();
    }

    fn rewind(&mut self, keep: usize) {
        let recorded = self.speculated.expect("rewinding without a speculation");
        assert!(keep <= recorded, "rewinding to {keep} of {recorded} speculated positions");
        let dropped = recorded - keep;
        self.tokens.iter_mut().for_each(|log| log.truncate(log.len() - dropped));
        self.inputs.iter_mut().for_each(|log| log.truncate(log.len() - dropped * self.width));
        self.commit();
    }

    /// Token ids are far below 2²⁴ and so exact as `f32`.
    fn snapshot(&self) -> Snapshot {
        let last = |log: &Vec<f32>| log[log.len() - self.history * self.width..].to_vec();
        let ids = |log: &Vec<u32>| log[log.len() - self.context..].iter().map(|&id| id as f32).collect::<Vec<_>>();
        Snapshot { conv: self.inputs.iter().flat_map(last).collect(), recurrent: self.tokens.iter().flat_map(ids).collect() }
    }

    fn restore(&mut self, saved: &Snapshot) {
        let (tokens, inputs) = (self.context, self.history * self.width);
        for (b, log) in self.tokens.iter_mut().enumerate() {
            log.clear();
            log.extend(saved.recurrent[b * tokens..][..tokens].iter().map(|&id| id as u32));
        }
        for (b, log) in self.inputs.iter_mut().enumerate() {
            log.clear();
            log.extend_from_slice(&saved.conv[b * inputs..][..inputs]);
        }
        self.speculated = None;
    }

    fn reset(&mut self) {
        for (tokens, inputs) in self.tokens.iter_mut().zip(&mut self.inputs) {
            tokens.clear();
            tokens.resize(self.context, self.boundary);
            inputs.clear();
            inputs.resize(self.history * self.width, 0.0);
        }
        self.speculated = None;
    }

    fn floats(&self) -> [usize; 2] {
        [self.history * self.width, self.context].map(|n| n * self.tokens.len())
    }
}

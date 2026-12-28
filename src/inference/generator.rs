//! The stateful [`Generator`]: its KV cache, history and prompt feeding.

use super::multimodal::VisionState;
use super::prefill::PrefillWatch;
use super::{Drafter, Speculator, PREFILL_CHUNK};
use crate::data::Tokens;
use crate::dtype::DType;
use crate::memory::MemoryBudget;
use crate::models::{KvCache, Transformer};
use crate::nn::Module;
use crate::tensor::{NoGradGuard, Tensor};
use crate::{bail, Result, TritError};

/// Stateful generator: the KV cache survives between calls, so a chat can
/// keep appending turns without re-processing the conversation.
///
/// With a [`Speculator`] every forward pass while decoding also checks a few
/// guessed tokens (see [`speculative`](super::speculative)); the output is that of plain decoding.
pub struct Generator<'m> {
    pub(super) model: &'m Transformer,
    /// May run ahead of `history` by guessed tokens while decoding.
    pub(super) cache: KvCache,
    pub(super) history: Vec<u32>,
    pub(super) last_logits: Option<Vec<f32>>,
    /// Images in the history and of the tokens fed next.
    pub(super) vision: VisionState,
    pub(super) speculator: Option<Box<Speculator<'m>>>,
    pub(super) watch: PrefillWatch,
}

impl<'m> Generator<'m> {
    /// Allocate a cache of the default type for up to `context` tokens
    /// (bounded by the model and by available memory).
    pub fn new(model: &'m Transformer, context: usize) -> Result<Self> {
        Self::with_cache(model, context, KvCache::default_dtype())
    }

    /// [`Generator::new`] with keys and values stored as `dtype` (`f32`, `f16` or `bf16`).
    pub fn with_cache(model: &'m Transformer, context: usize, dtype: DType) -> Result<Self> {
        Self::with_checkpoints(model, context, dtype, KvCache::DEFAULT_CHECKPOINTS)
    }

    /// [`Generator::with_cache`] keeping at most `checkpoints` (at least 1)
    /// checkpoints of recurrent layers, whose copies the memory check counts
    /// (see [`KvCache::checkpoint`]).
    pub fn with_checkpoints(model: &'m Transformer, context: usize, dtype: DType, checkpoints: usize) -> Result<Self> {
        KvCache::check_dtype(dtype)?;
        let (context, checkpoints) = (context.min(model.config().max_seq_len).max(1), checkpoints.max(1));
        MemoryBudget::detect().check(model.config().kv_cache_bytes(1, context, dtype, checkpoints), "KV cache")?;
        model.eval();
        let mut cache = model.new_cache(1, context, dtype)?;
        cache.set_max_checkpoints(checkpoints);
        Ok(Self {
            model,
            cache,
            history: Vec::new(),
            last_logits: None,
            vision: Default::default(),
            speculator: None,
            watch: Default::default(),
        })
    }

    pub fn model(&self) -> &'m Transformer {
        self.model
    }

    /// Decode speculatively with `speculator` (`None`: plain decoding). Its
    /// draft model must have the vocabulary size of this model, a
    /// prediction head must be this model's.
    pub fn set_speculator(&mut self, speculator: Option<Speculator<'m>>) -> Result<()> {
        match speculator.as_ref().and_then(Speculator::drafter) {
            Some(Drafter::Model(draft)) => {
                let (v, d) = (self.model.config().vocab_size, draft.model().config().vocab_size);
                if v != d {
                    bail!(Config, "the draft model's vocabulary has {d} entries, the model's {v}");
                }
            }
            Some(Drafter::Mtp(head)) if !std::ptr::eq(head.model(), self.model) => {
                bail!(Config, "the prediction head guesses for another model")
            }
            _ => {}
        }
        self.speculator = speculator.map(Box::new);
        Ok(())
    }

    pub fn speculator(&self) -> Option<&Speculator<'m>> {
        self.speculator.as_deref()
    }

    /// Tokens currently in the context.
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    pub fn context_capacity(&self) -> usize {
        self.cache.capacity()
    }

    pub fn cache_bytes(&self) -> usize {
        self.cache.memory_bytes()
    }

    /// Forget the conversation.
    pub fn reset(&mut self) {
        self.cache.clear();
        self.history.clear();
        self.last_logits = None;
        self.vision.clear();
        if let Some(s) = &mut self.speculator {
            s.reset();
        }
    }

    /// Prepare to process `prompt` from scratch while keeping as much of the
    /// cached context as possible: the cache and history are truncated to
    /// their longest common prefix with `prompt` (with recurrent layers, to
    /// the latest checkpoint within it), and the length of that prefix is
    /// returned. Feeding `prompt[n..]` next then gives the same result as
    /// feeding all of `prompt` to a fresh generator.
    ///
    /// At least one prompt token is always left to feed, so that logits for
    /// the next token exist.
    pub fn resume_from(&mut self, prompt: &[u32]) -> usize {
        // Image tokens of the history are not part of a prompt without images.
        self.resume_with_images(prompt, &[])
    }

    /// Tell the speculator the model's hidden states from position `len` on
    /// may change (see [`Speculator::forget_from`]).
    pub(super) fn forget_from(&mut self, len: usize) {
        if let Some(s) = &mut self.speculator {
            s.forget_from(len);
        }
    }

    /// Truncate to `keep` tokens, a length the cache can return to.
    pub(super) fn keep_prefix(&mut self, keep: usize) {
        let kept = self.cache.truncate(keep);
        debug_assert_eq!(kept, keep.min(self.history.len()), "truncating to a length the cache cannot return to");
        self.history.truncate(keep);
        self.vision.truncate(keep);
        self.last_logits = None;
    }

    /// Most checkpoints of recurrent layers kept ([`Generator::with_checkpoints`]).
    pub fn max_checkpoints(&self) -> usize {
        self.cache.max_checkpoints()
    }

    /// Run `tokens` through the model, returning the logits after the last one.
    pub fn feed(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return self.last_logits.clone().ok_or_else(|| TritError::config("nothing to condition on: empty prompt"));
        }
        self.cache.commit();
        Ok(self.extend(tokens, 1)?.pop().expect("logits of the last position"))
    }

    /// Append `tokens` (not empty) to the context, returning the logits after
    /// each of the last `positions`.
    pub(super) fn extend(&mut self, tokens: &[u32], positions: usize) -> Result<Vec<Vec<f32>>> {
        let rows = self.run(tokens, positions)?;
        self.history.extend_from_slice(tokens);
        self.last_logits = rows.last().cloned();
        Ok(rows)
    }

    /// Run `tokens` (not empty) through the model and the cache, returning the
    /// logits after each of the last `positions` (all within the last
    /// [`PREFILL_CHUNK`]-token chunk); the history is left alone.
    pub(super) fn run(&mut self, tokens: &[u32], positions: usize) -> Result<Vec<Vec<f32>>> {
        if tokens.len() > self.cache.remaining() {
            bail!(Config, "context overflow: {} cached + {} new > {} capacity", self.cache.len(), tokens.len(), self.cache.capacity());
        }
        if self.vision.has_pending() {
            debug_assert_eq!(positions, 1, "images are only fed with the prompt");
            return self.feed_multimodal(tokens);
        }
        let _no_grad = NoGradGuard::new();
        let mut hidden = None;
        for (c, chunk) in tokens.chunks(PREFILL_CHUNK).enumerate() {
            let h = self.model.forward_hidden(&Tokens::single(chunk), Some(&mut self.cache));
            let fed = &tokens[..c * PREFILL_CHUNK + chunk.len()];
            self.observe(fed, &h)?;
            if fed.len() < tokens.len() && !self.go_on(tokens) {
                return Err(self.cancel_after(fed));
            }
            hidden = Some(h);
        }
        let logits = self.model.last_logits(&hidden.expect("tokens to run"), positions).to_vec();
        Ok(logits.chunks(self.model.config().vocab_size).map(<[f32]>::to_vec).collect())
    }

    /// Hand the final hidden states `hidden` of the last tokens of `fed`
    /// (tokens being fed after the history) to the speculator.
    pub(super) fn observe(&mut self, fed: &[u32], hidden: &Tensor) -> Result<()> {
        match &mut self.speculator {
            Some(s) => s.observe(&self.history, fed, hidden),
            None => Ok(()),
        }
    }

    /// Feed `prompt` and checkpoint the cache at message boundaries (see
    /// [`Generator::checkpoint_cuts`]), so that a later request resending a
    /// part of it can resume through recurrent layers, and so that the
    /// prefix up to the last boundary can be saved ([`KvCache::save`]).
    pub(super) fn feed_prompt(&mut self, prompt: &[u32], marker: Option<u32>) -> Result<Vec<f32>> {
        if prompt.is_empty() {
            return self.feed(prompt);
        }
        self.watched(prompt, |g| {
            let mut start = 0;
            for at in g.checkpoint_cuts(prompt, marker) {
                if at > start {
                    g.feed(&prompt[start..at])?;
                    if !g.go_on(prompt) {
                        return Err(g.cancel_after(&[]));
                    }
                }
                g.cache.checkpoint();
                start = at;
            }
            g.feed(&prompt[start..])
        })
    }

    /// Indices of `prompt` (fed after the history) to checkpoint before:
    /// with `marker` (the token opening a turn), before the first turn after
    /// the first one of the context (the end of the system prompt and tools,
    /// shared by every conversation that has them) and before the last
    /// [`KvCache::max_checkpoints`]` - 1` turns (the last one is the reply
    /// header, rendered differently once the reply is part of the history);
    /// without one in the prompt, before its last token (resuming always
    /// leaves one prompt token to feed).
    pub(super) fn checkpoint_cuts(&self, prompt: &[u32], marker: Option<u32>) -> Vec<usize> {
        let base = self.history.len();
        let marks: Vec<usize> = match marker {
            Some(m) => (0..prompt.len()).filter(|&i| prompt[i] == m && base + i > 0).collect(),
            None => Vec::new(),
        };
        if marks.is_empty() {
            return vec![prompt.len() - 1];
        }
        let max = self.cache.max_checkpoints();
        let mut cuts = marks[marks.len().saturating_sub((max - 1).max(1))..].to_vec();
        let first_turn_seen = marker.is_some_and(|m| self.history.iter().skip(1).any(|&t| t == m));
        if max > 1 && !first_turn_seen && marks[0] < cuts[0] {
            cuts.insert(0, marks[0]);
        }
        cuts
    }
}

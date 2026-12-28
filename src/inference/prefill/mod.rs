//! Watching a [`Generator`] process a prompt, and cancelling it: on a small
//! CPU a long prompt takes minutes, during which nothing is generated that
//! could report progress or ask whether anybody still waits for the reply.

use super::Generator;
use crate::{Result, TritError};

/// Called while a prompt is processed, whenever more of it follows, with the
/// tokens processed so far and all those to process; returning `false`
/// cancels the rest ([`TritError::Cancelled`]).
pub type PrefillHook = Box<dyn FnMut(usize, usize) -> bool + Send>;

/// The hook of a [`Generator`], and the prompt it watches.
#[derive(Default)]
pub(super) struct PrefillWatch {
    hook: Option<PrefillHook>,
    /// Length of the history before the prompt being fed in pieces, and the
    /// prompt's length ([`Generator::watched`]).
    span: Option<(usize, usize)>,
}

impl Generator<'_> {
    /// Call `hook` between the forward passes over a prompt, i.e. every
    /// [`PREFILL_CHUNK`](super::PREFILL_CHUNK) tokens at least, and after every
    /// image encoded. A prompt that fits one pass never calls it.
    ///
    /// When it cancels, the feed fails with [`TritError::Cancelled`] and the
    /// tokens processed so far stay in the context, so that feeding the same
    /// prompt again ([`Generator::resume_from`]) goes on from there. Tokens
    /// fed together with images go back to where that feed started. The hook
    /// also watches a draft model process the prompt after this model did,
    /// which counts its own tokens; a prediction head is not watched.
    pub fn set_prefill_hook(&mut self, hook: PrefillHook) {
        self.watch.hook = Some(hook);
    }

    /// Take the hook of [`Generator::set_prefill_hook`] out again.
    pub fn take_prefill_hook(&mut self) -> Option<PrefillHook> {
        // The draft model still has it if processing its prompt panicked.
        let lent = self.speculator.as_mut().and_then(|s| s.draft_mut()).and_then(|d| d.watch.hook.take());
        self.watch.hook.take().or(lent)
    }

    /// Feed `prompt` with `feed`, in several calls of [`Generator::feed`]
    /// whose progress is reported as that of one prompt.
    pub(super) fn watched<T>(&mut self, prompt: &[u32], feed: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        self.watch.span = Some((self.history.len(), prompt.len()));
        let result = feed(self);
        self.watch.span = None;
        if result.is_ok() {
            self.cache.spare_checkpoint(None);
        }
        result
    }

    /// Report the progress of feeding `tokens` (more of which, or of the
    /// prompt they belong to, follow): whether to go on.
    pub(super) fn go_on(&mut self, tokens: &[u32]) -> bool {
        let Some(hook) = &mut self.watch.hook else { return true };
        let (start, total) = self.watch.span.unwrap_or((self.history.len(), tokens.len()));
        hook(self.cache.len() - start, total)
    }

    /// Cancel a feed after `fed`, tokens in the cache but not in the history
    /// yet: the context now ends with them, wherever that is, and can be
    /// resumed from there.
    pub(super) fn cancel_after(&mut self, fed: &[u32]) -> TritError {
        self.spare_start();
        self.history.extend_from_slice(fed);
        self.last_logits = None;
        if self.cache.has_linear() {
            self.cache.checkpoint_beside_spared();
        }
        TritError::Cancelled
    }

    /// Keep the latest checkpoint before the prompt being cancelled (or
    /// before the first one, if it is cancelled again and again), whatever
    /// checkpoints it and its successors take: the context returns there if
    /// nobody asks for the prompt any more, and is saved up to there.
    pub(super) fn spare_start(&mut self) {
        if self.cache.spared_checkpoint().is_none() {
            let start = self.watch.span.map_or(self.history.len(), |(start, _)| start);
            let latest = self.cache.checkpoints().rfind(|&at| at <= start).unwrap_or(0);
            self.cache.spare_checkpoint(Some(latest));
        }
    }

    /// Go back to the first `len` tokens of the context, or with recurrent
    /// layers to the latest checkpoint within them, without feeding any again
    /// (see [`Generator::rewind`]); a draft model goes back with it.
    pub(super) fn cut_back(&mut self, len: usize) {
        let keep = self.cache.reachable(len);
        self.forget_from(keep);
        self.keep_prefix(keep);
        if let Some(d) = self.speculator.as_mut().and_then(|s| s.draft_mut()) {
            d.cut_back(len);
        }
    }

    /// Have the speculator process the context as well, watched by the same hook.
    pub(super) fn prefill_speculator(&mut self, cfg: &super::GenerationConfig) -> Result<()> {
        let Some(s) = &mut self.speculator else { return Ok(()) };
        if let Some(d) = s.draft_mut() {
            d.watch.hook = self.watch.hook.take();
        }
        let result = s.prefill(&self.history, cfg.checkpoint_before, &cfg.sampling);
        if let Some(d) = s.draft_mut() {
            self.watch.hook = d.watch.hook.take();
        }
        result
    }
}

#[cfg(test)]
mod tests;

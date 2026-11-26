//! Contexts taken out of a [`Generator`] and put back ([`SavedContext`]).

use std::collections::HashSet;

use crate::inference::multimodal::{reusable_prefix, starts_with};
use crate::inference::{Generator, ImageSpan};
use crate::models::CacheState;
use crate::Result;

/// A generator's context up to its latest checkpoint (a message boundary,
/// see [`crate::models::KvCache::checkpoint`]): tokens, images and the
/// cache there, with the draft model's own context when decoding
/// speculatively.
#[derive(Clone)]
pub struct SavedContext {
    pub(super) tokens: Vec<u32>,
    pub(super) images: Vec<ImageSpan>,
    pub(super) cache: CacheState,
    pub(super) draft: Option<Box<SavedContext>>,
}

impl SavedContext {
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Length of the prefix of a prompt `ids` with `images` that a
    /// generator restoring this context resumes from (as
    /// [`Generator::reusable`] for the live context).
    pub fn reusable(&self, ids: &[u32], images: &[ImageSpan]) -> usize {
        reusable_prefix(&self.tokens, &self.images, ids, images, |n| self.cache.reachable(n))
    }

    /// Bytes held, but for checkpoints in `seen` (shared between contexts).
    pub fn bytes(&self, seen: &mut HashSet<usize>) -> usize {
        std::mem::size_of_val(self.tokens.as_slice()) + self.cache.bytes(seen) + self.draft.as_ref().map_or(0, |d| d.bytes(seen))
    }

    /// Whether this context starts with all of `other` (tokens and images).
    pub fn extends(&self, other: &SavedContext) -> bool {
        starts_with(&self.tokens, &self.images, &other.tokens, &other.images)
    }
}

impl Generator<'_> {
    /// Copy of the context up to the latest checkpoint (the recurrent
    /// layers' checkpoint states are shared, not copied); see [`SavedContext`].
    pub fn save_context(&self) -> SavedContext {
        let cache = self.cache.save();
        let len = cache.len();
        SavedContext {
            tokens: self.history[..len].to_vec(),
            images: self.vision.history().iter().filter(|s| s.end() <= len).cloned().collect(),
            cache,
            draft: self.speculator.as_ref().and_then(|s| s.draft()).map(|d| Box::new(d.save_context())),
        }
    }

    /// Replace the context with the longest prefix of a prompt `ids` with
    /// `images` that `saved` holds ([`SavedContext::reusable`]) and return
    /// its length; the draft model, if any, restores its part likewise.
    /// [`Generator::resume_with_images`] then keeps all of it.
    ///
    /// Fails, leaving the context alone, when `saved` comes from a cache of
    /// another shape or is too long for this one.
    pub fn load_context(&mut self, saved: &SavedContext, ids: &[u32], images: &[ImageSpan]) -> Result<usize> {
        let keep = self.cache.restore(&saved.cache, saved.reusable(ids, images))?;
        self.history = saved.tokens[..keep].to_vec();
        self.vision.set_history(saved.images.iter().filter(|s| s.end() <= keep).cloned().collect());
        self.last_logits = None;
        if let (Some(d), Some(saved)) = (self.speculator.as_mut().and_then(|s| s.draft_mut()), &saved.draft) {
            // The draft model reads no images. Should its part not fit, it
            // catches up from its own context when it next decodes.
            d.load_context(saved, ids, &[]).ok();
        }
        Ok(keep)
    }

    /// Length of the context [`Generator::save_context`] would save.
    pub(super) fn saved_len(&self) -> usize {
        self.cache.checkpoints().next_back().unwrap_or(0)
    }
}

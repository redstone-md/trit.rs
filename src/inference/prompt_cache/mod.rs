//! Prompt caching across requests, like the automatic prefix caching of
//! hosted APIs.
//!
//! A [`Generator`] holds one live context. A [`PromptCache`] keeps more:
//! * in memory, up to [`PromptCacheConfig::slots`] saved contexts within
//!   [`PromptCacheConfig::ram_bytes`], least recently used evicted first,
//!   so that requests interleaving several conversations (the title and
//!   summary requests of coding agents, sub-agents, a second chat) each
//!   resume their own instead of evicting each other's;
//! * on disk ([`DiskConfig`]), contexts of at least
//!   [`DiskConfig::min_tokens`] tokens, which survive restarts: a coding
//!   agent's long system prompt and tool definitions are processed once.
//!
//! A saved context ([`SavedContext`]) ends at the live one's latest
//! checkpoint, a message boundary ([`crate::models::KvCache::checkpoint`]):
//! recurrent layers can only return there, and the reply after it is
//! rendered differently once it is part of the next request. It copies the
//! keys and values it holds (not the cache's whole capacity) and shares the
//! recurrent states of its checkpoints with the cache.
//!
//! Every request resumes from whichever of the live context, the saved
//! ones and the files holds the longest reusable prefix of its prompt
//! (taking checkpoints and images into account); the live context is
//! saved first when the request would discard much of it and it fits the
//! memory budget on its own.
//!
//! What a request fed before it was cancelled ([`PromptCache::cancelled`])
//! stays in the live context for the case that it is sent again, but is never
//! saved: for any other request the live context is cut back to what the
//! cancelled one had reused, and what it replaced was saved as for any request.

mod context;
mod disk;
mod file;

use std::collections::HashSet;

pub use context::SavedContext;
pub use disk::DiskConfig;

use self::disk::DiskCache;
use self::file::ModelKey;
use crate::inference::{Generator, ImageSpan};
use crate::memory::{format_bytes, MemoryBudget};
use crate::Result;

/// The live context is saved before a request discards at least this many of its tokens.
const MIN_SAVED_TOKENS: usize = 32;
/// A file is read only when it holds at least this many more reusable
/// tokens than the memory does (processing a few tokens is cheaper).
const MIN_DISK_GAIN: usize = 16;

/// Settings of a [`PromptCache`].
#[derive(Debug, Clone)]
pub struct PromptCacheConfig {
    /// Saved contexts kept in memory besides the live one (0: none).
    pub slots: usize,
    /// Most bytes of saved contexts in memory.
    pub ram_bytes: u64,
    /// Saved contexts on disk, if any.
    pub disk: Option<DiskConfig>,
}

impl PromptCacheConfig {
    pub const DEFAULT_SLOTS: usize = 4;

    /// Memory for saved contexts unless set: an eighth of the RAM.
    pub fn default_ram_bytes() -> u64 {
        MemoryBudget::detect().total / 8
    }
}

impl Default for PromptCacheConfig {
    fn default() -> Self {
        Self { slots: Self::DEFAULT_SLOTS, ram_bytes: Self::default_ram_bytes(), disk: None }
    }
}

/// Where the reused prefix of a prompt came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheHit {
    /// Nothing was reused.
    Miss,
    /// The generator's live context.
    Live,
    /// A context saved in memory.
    Memory,
    /// A file.
    Disk,
}

/// Outcome of [`PromptCache::resume`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Resumed {
    /// Prompt tokens reused: the prompt is fed from here.
    pub tokens: usize,
    pub hit: CacheHit,
}

/// A context saved in memory.
struct Slot {
    context: SavedContext,
    /// [`PromptCache::clock`] when last used.
    used: u64,
}

/// Contexts saved besides a generator's live one (see the module documentation).
pub struct PromptCache {
    config: PromptCacheConfig,
    slots: Vec<Slot>,
    /// Requests seen.
    clock: u64,
    /// The live context past this length was fed by the last request, or by
    /// cancelled ones before it.
    base: usize,
    /// The live context past `base` is what cancelled requests fed, and no
    /// request that goes on from it had its prompt processed yet.
    cancelled: bool,
    disk: Option<DiskCache>,
}

impl PromptCache {
    /// A cache for the contexts of `generator` (opening the disk cache, if
    /// configured, for its model, draft model and cache type).
    pub fn new(config: PromptCacheConfig, generator: &Generator<'_>) -> Result<Self> {
        let disk = match &config.disk {
            Some(d) => {
                let mut models = vec![ModelKey { fingerprint: generator.model().fingerprint(), shape: generator.cache.shape() }];
                if let Some(draft) = generator.speculator().and_then(|s| s.draft()) {
                    models.push(ModelKey { fingerprint: draft.model().fingerprint(), shape: draft.cache.shape() });
                }
                Some(DiskCache::open(d.clone(), models)?)
            }
            None => None,
        };
        Ok(Self { config, slots: Vec::new(), clock: 0, base: 0, cancelled: false, disk })
    }

    pub fn config(&self) -> &PromptCacheConfig {
        &self.config
    }

    /// Contexts saved in memory.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Bytes of the contexts saved in memory (shared checkpoints counted once).
    pub fn ram_bytes(&self) -> u64 {
        let mut seen = HashSet::new();
        self.slots.iter().map(|s| s.context.bytes(&mut seen) as u64).sum()
    }

    /// One line describing the cache.
    pub fn describe(&self) -> String {
        let c = &self.config;
        let mut line = format!("prompt cache: {} saved contexts in up to {} of RAM", c.slots, format_bytes(c.ram_bytes));
        if let Some(d) = &self.disk {
            line += &format!(
                "; on disk in {} (up to {}, prompts of ≥ {} tokens): {} files, {}",
                d.dir().display(),
                format_bytes(d.config().max_bytes),
                d.config().min_tokens,
                d.len(),
                format_bytes(d.bytes())
            );
        }
        line
    }

    /// Make `g` hold the longest cached prefix of a prompt `ids` with
    /// `images` (from its live context, memory or disk) and prepare it to
    /// feed the rest, `ids[n..]` for the returned `n` (see
    /// [`Generator::resume_with_images`]).
    pub fn resume(&mut self, g: &mut Generator<'_>, ids: &[u32], images: &[ImageSpan]) -> Resumed {
        self.clock += 1;
        let live = g.reusable(ids, images);
        let slot = self.slots.iter().enumerate().map(|(i, s)| (s.context.reusable(ids, images), i)).filter(|&(n, _)| n > live).max();
        let best = slot.map_or(live, |(n, _)| n);
        let file = self.disk.as_mut().and_then(|d| d.find(ids, images)).filter(|&(n, _)| n >= best + MIN_DISK_GAIN);
        // What a cancelled request left is worth going on from, but not saving.
        let goes_on = self.cancelled && file.is_none() && slot.is_none() && live > self.base;
        if self.cancelled && !goes_on {
            g.cut_back(self.base);
        }
        // It stays unsaved until a request going on from it is processed.
        self.cancelled = goes_on;
        // What the live context would lose is saved first, if it fits the budget.
        let kept = if file.is_some() || slot.is_some() { 0 } else { live };
        let fits = !goes_on && self.config.slots > 0 && g.saved_bytes() <= self.config.ram_bytes;
        let outgoing = (g.saved_len() >= kept + MIN_SAVED_TOKENS && fits).then(|| g.save_context());
        let mut hit = if live > 0 { CacheHit::Live } else { CacheHit::Miss };
        if let Some((_, i)) = file {
            let loaded = self.disk.as_mut().expect("a disk cache").load(i, ids, images).and_then(|ctx| g.load_context(&ctx, ids, images));
            match loaded {
                Ok(_) => hit = CacheHit::Disk,
                Err(e) => eprintln!("prompt cache: {e}"),
            }
        }
        if let (Some((n, i)), false) = (slot, hit == CacheHit::Disk) {
            if g.load_context(&self.slots[i].context, ids, images).is_ok() {
                hit = CacheHit::Memory;
                self.slots[i].used = self.clock;
                // The live context carries on all of it.
                if n == self.slots[i].context.len() {
                    self.slots.remove(i);
                }
            }
        }
        if let Some(context) = outgoing {
            self.insert(context);
        }
        let tokens = g.resume_with_images(ids, images);
        if !goes_on {
            self.base = tokens;
        }
        Resumed { tokens, hit }
    }

    /// The request resumed last, of `prompt` tokens, was cancelled while they
    /// were being processed ([`TritError::Cancelled`](crate::TritError::Cancelled)):
    /// unless the next one goes on from what it fed, that is forgotten. A
    /// prompt that `g` holds in full (all but its draft model processed it)
    /// is as good as any other.
    pub fn cancelled(&mut self, g: &Generator<'_>, prompt: usize) {
        self.cancelled = g.history().len() < prompt;
    }

    /// After a request whose prompt was processed: save the context of `g`
    /// to disk if it is worth it (see [`DiskConfig`]).
    pub fn finish(&mut self, g: &Generator<'_>) {
        self.cancelled = false;
        if let Some(d) = &mut self.disk {
            d.offer(g);
        }
    }

    /// Wait until contexts being saved to disk are written.
    pub fn flush(&mut self) {
        if let Some(d) = &mut self.disk {
            d.flush();
        }
    }

    /// Keep `context` in memory, unless one saved restores all of it;
    /// saved ones it restores all of are dropped.
    fn insert(&mut self, context: SavedContext) {
        if let Some(s) = self.slots.iter_mut().find(|s| s.context.restores(&context)) {
            s.used = self.clock;
            return;
        }
        self.slots.retain(|s| !context.restores(&s.context));
        self.slots.push(Slot { context, used: self.clock });
        while self.slots.len() > self.config.slots || self.ram_bytes() > self.config.ram_bytes {
            let oldest = self.slots.iter().enumerate().min_by_key(|(_, s)| s.used).map(|(i, _)| i).expect("a saved context");
            self.slots.remove(oldest);
        }
    }
}

#[cfg(test)]
mod tests;

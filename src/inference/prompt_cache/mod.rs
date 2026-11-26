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
        Ok(Self { config, slots: Vec::new(), clock: 0, disk })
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
        // What the live context would lose is saved first, if it fits the budget.
        let kept = if file.is_some() || slot.is_some() { 0 } else { live };
        let fits = self.config.slots > 0 && g.saved_bytes() <= self.config.ram_bytes;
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
        Resumed { tokens: g.resume_with_images(ids, images), hit }
    }

    /// After a request: save the context of `g` to disk if it is worth it
    /// (see [`DiskConfig`]).
    pub fn finish(&mut self, g: &Generator<'_>) {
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
mod tests {
    use super::*;
    use crate::dtype::DType;
    use crate::inference::{GenerationConfig, SamplingConfig};
    use crate::models::Transformer;
    use crate::testing::{tiny_hybrid_config, TempDir};

    const MARKER: u32 = 19;
    const CONTEXT: usize = 256;

    fn model(seed: u64) -> Transformer {
        crate::rng::manual_seed(seed);
        Transformer::new(tiny_hybrid_config(20, CONTEXT)).unwrap()
    }

    fn cfg() -> GenerationConfig {
        GenerationConfig { max_new_tokens: 3, sampling: SamplingConfig::greedy(), checkpoint_before: Some(MARKER), ..Default::default() }
    }

    /// A system turn of 40 tokens drawn from `seed`, the `turns` and a reply header.
    fn conversation(seed: u32, turns: &[&[u32]]) -> Vec<u32> {
        let mut ids = vec![MARKER];
        ids.extend((0..40).map(|i| (i * 7 + seed * 3) % 18 + 1));
        for t in turns {
            ids.push(MARKER);
            ids.extend(*t);
        }
        ids.extend([MARKER, 2]);
        ids
    }

    fn memory(slots: usize) -> PromptCacheConfig {
        PromptCacheConfig { slots, ram_bytes: 1 << 30, disk: None }
    }

    fn on_disk(dir: &TempDir) -> PromptCacheConfig {
        PromptCacheConfig { disk: Some(DiskConfig { dir: dir.path().to_path_buf(), max_bytes: 1 << 30, min_tokens: 16 }), ..memory(2) }
    }

    /// Serve `ids` from `cache`, checking the reply against a fresh generator's.
    fn request(cache: &mut PromptCache, g: &mut Generator<'_>, ids: &[u32]) -> Resumed {
        let resumed = cache.resume(g, ids, &[]);
        let reply = g.generate(&ids[resumed.tokens..], &cfg(), |_| true).unwrap().tokens;
        cache.finish(g);
        let fresh = Generator::with_cache(g.model(), CONTEXT, DType::F32).unwrap().generate(ids, &cfg(), |_| true).unwrap().tokens;
        assert_eq!(reply, fresh, "prompt {ids:?}");
        resumed
    }

    fn hit(tokens: usize, hit: CacheHit) -> Resumed {
        Resumed { tokens, hit }
    }

    /// The context files in the model directories of `dir`.
    fn saved_files(dir: &TempDir) -> Vec<std::path::PathBuf> {
        let files = std::fs::read_dir(dir.path()).unwrap().flat_map(|d| std::fs::read_dir(d.unwrap().path()).unwrap());
        files.map(|f| f.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == file::EXTENSION)).collect()
    }

    #[test]
    fn interleaved_conversations_resume_their_own_context() {
        let m = model(1);
        let mut g = Generator::with_cache(&m, CONTEXT, DType::F32).unwrap();
        let mut cache = PromptCache::new(memory(2), &g).unwrap();
        let (a, b) = (conversation(1, &[&[5, 6, 7]]), conversation(2, &[&[8, 9]]));
        assert_eq!(request(&mut cache, &mut g, &a), hit(0, CacheHit::Miss));
        // Another system prompt: the first conversation is saved, not lost.
        assert_eq!(request(&mut cache, &mut g, &b), hit(0, CacheHit::Miss));
        assert_eq!(cache.len(), 1);
        // Each resent with a new turn resumes before its reply header.
        let a2 = conversation(1, &[&[5, 6, 7], &[3, 3], &[4]]);
        assert_eq!(request(&mut cache, &mut g, &a2), hit(a.len() - 2, CacheHit::Memory));
        let b2 = conversation(2, &[&[8, 9], &[1, 2]]);
        assert_eq!(request(&mut cache, &mut g, &b2), hit(b.len() - 2, CacheHit::Memory));
        // A third conversation on the same system prompt starts from it.
        let a3 = conversation(1, &[&[7, 7, 7]]);
        assert_eq!(request(&mut cache, &mut g, &a3), hit(41, CacheHit::Memory));
        // The second conversation was saved again rather than duplicated.
        assert_eq!(cache.len(), 2);
        assert!(cache.ram_bytes() > 0);
    }

    #[test]
    fn draft_models_resume_their_own_context_too() {
        use crate::inference::{Drafter, SpeculationConfig, Speculator};
        let (m, d) = (model(7), model(8));
        let mut g = Generator::with_cache(&m, CONTEXT, DType::F32).unwrap();
        let draft = Generator::with_cache(&d, CONTEXT, DType::F32).unwrap();
        g.set_speculator(Some(Speculator::new(SpeculationConfig::default(), Some(Drafter::Model(draft))).unwrap())).unwrap();
        let mut cache = PromptCache::new(memory(2), &g).unwrap();
        let (a, b) = (conversation(1, &[&[5, 6, 7]]), conversation(2, &[&[8, 9]]));
        request(&mut cache, &mut g, &a);
        request(&mut cache, &mut g, &b);
        let a2 = conversation(1, &[&[5, 6, 7], &[3]]);
        let n = cache.resume(&mut g, &a2, &[]).tokens;
        assert_eq!(n, a.len() - 2);
        // The draft model got back its context of the conversation as well.
        let draft = g.speculator().and_then(|s| s.draft()).unwrap();
        assert_eq!(draft.history(), &a2[..n]);
        // Speculative decoding gives the plain reply.
        assert_eq!(request(&mut cache, &mut g, &a2).tokens, n);
    }

    #[test]
    fn the_least_recently_used_context_is_evicted() {
        let m = model(2);
        let (a, b, c) = (conversation(1, &[&[5]]), conversation(2, &[&[6]]), conversation(3, &[&[7]]));
        let resend = |ids: &[u32]| [&ids[..ids.len() - 2], &[4, MARKER, 2]].concat();
        // One slot: `a` is evicted by `b`, which is still there after `c`.
        let mut g = Generator::with_cache(&m, CONTEXT, DType::F32).unwrap();
        let mut cache = PromptCache::new(memory(1), &g).unwrap();
        for ids in [&a, &b, &c] {
            request(&mut cache, &mut g, ids);
        }
        assert_eq!(request(&mut cache, &mut g, &resend(&a)).hit, CacheHit::Miss);
        assert_eq!(request(&mut cache, &mut g, &resend(&c)), hit(c.len() - 2, CacheHit::Memory));
        // No room in memory: nothing is kept but the live context.
        let mut g = Generator::with_cache(&m, CONTEXT, DType::F32).unwrap();
        let mut cache = PromptCache::new(PromptCacheConfig { ram_bytes: 1, ..memory(4) }, &g).unwrap();
        for ids in [&a, &b, &resend(&a)] {
            assert_eq!(request(&mut cache, &mut g, ids).hit, CacheHit::Miss);
        }
        assert!(cache.is_empty());
    }

    #[test]
    fn a_rewound_conversation_is_kept_beside_the_longer_one() {
        let m = model(9);
        let mut g = Generator::with_cache(&m, CONTEXT, DType::F32).unwrap();
        let mut cache = PromptCache::new(memory(4), &g).unwrap();
        let turns: Vec<Vec<u32>> = (0..8).map(|t| vec![t % 9 + 3, 2 * t % 7 + 3]).collect();
        let turns: Vec<&[u32]> = turns.iter().map(Vec::as_slice).collect();
        let (long, side) = (conversation(1, &turns), conversation(2, &[&[8, 9]]));
        request(&mut cache, &mut g, &long);
        request(&mut cache, &mut g, &side);
        // Rewound to its third turn: the long conversation's checkpoints
        // only reach back to the end of the system prompt.
        let rewound = conversation(1, &turns[..3]);
        assert_eq!(request(&mut cache, &mut g, &rewound), hit(41, CacheHit::Memory));
        request(&mut cache, &mut g, &side);
        // The rewound conversation was saved although the long one starts with it.
        let next = conversation(1, &[&turns[..3], &[&[5, 5], &[6]]].concat());
        assert_eq!(request(&mut cache, &mut g, &next), hit(rewound.len() - 2, CacheHit::Memory));
    }

    #[test]
    fn a_context_beyond_the_memory_budget_evicts_nothing() {
        let m = model(10);
        let (small, big) = (conversation(1, &[&[5]]), conversation(2, &[&[6; 60], &[7; 60]]));
        let bytes = |ids: &[u32]| {
            let mut g = Generator::with_cache(&m, CONTEXT, DType::F32).unwrap();
            g.generate(ids, &cfg(), |_| true).unwrap();
            g.save_context().bytes(&mut HashSet::new()) as u64
        };
        let (s, b) = (bytes(&small), bytes(&big));
        assert!(s < b);
        let mut g = Generator::with_cache(&m, CONTEXT, DType::F32).unwrap();
        let mut cache = PromptCache::new(PromptCacheConfig { ram_bytes: (s + b) / 2, ..memory(4) }, &g).unwrap();
        for ids in [&small, &big, &conversation(3, &[&[8]])] {
            request(&mut cache, &mut g, ids);
        }
        // The big context was not kept, and did not push the small one out.
        assert_eq!(cache.len(), 1);
        let resend = [&small[..small.len() - 2], &[4, MARKER, 2]].concat();
        assert_eq!(request(&mut cache, &mut g, &resend), hit(small.len() - 2, CacheHit::Memory));
    }

    #[test]
    fn files_are_kept_unless_a_new_one_restores_all_of_them() {
        let dir = TempDir::new("prompt-cache-prefixes");
        let m = model(11);
        let (system, a) = (conversation(1, &[]), conversation(1, &[&[5; 20]]));
        let b = conversation(1, &[&[8, 8]]);
        // With one checkpoint the file of `a` cannot restore the system prompt.
        let mut g = Generator::with_checkpoints(&m, CONTEXT, DType::F32, 1).unwrap();
        let mut cache = PromptCache::new(on_disk(&dir), &g).unwrap();
        for ids in [&system, &a] {
            request(&mut cache, &mut g, ids);
            cache.flush();
        }
        assert_eq!(saved_files(&dir).len(), 2);
        let mut g = Generator::with_cache(&m, CONTEXT, DType::F32).unwrap();
        let mut cache = PromptCache::new(on_disk(&dir), &g).unwrap();
        assert_eq!(request(&mut cache, &mut g, &b), hit(41, CacheHit::Disk));
        // With a checkpoint there, the file of a longer conversation replaces it.
        let dir = TempDir::new("prompt-cache-prefixes-replaced");
        let mut g = Generator::with_cache(&m, CONTEXT, DType::F32).unwrap();
        let mut cache = PromptCache::new(on_disk(&dir), &g).unwrap();
        for ids in [&system, &a] {
            request(&mut cache, &mut g, ids);
            cache.flush();
        }
        assert_eq!(saved_files(&dir).len(), 1);
    }

    #[test]
    fn contexts_beyond_the_disk_budget_are_not_written() {
        let dir = TempDir::new("prompt-cache-disk-budget");
        let m = model(12);
        let (small, big) = (conversation(1, &[&[5]]), conversation(2, &[&[6; 60], &[7; 60]]));
        let config = |max_bytes| PromptCacheConfig {
            disk: Some(DiskConfig { dir: dir.path().to_path_buf(), max_bytes, min_tokens: 16 }),
            ..memory(2)
        };
        let mut g = Generator::with_cache(&m, CONTEXT, DType::F32).unwrap();
        let mut cache = PromptCache::new(config(1 << 30), &g).unwrap();
        request(&mut cache, &mut g, &small);
        cache.flush();
        let file = saved_files(&dir).remove(0);
        let budget = std::fs::metadata(&file).unwrap().len() * 2;
        let mut g = Generator::with_cache(&m, CONTEXT, DType::F32).unwrap();
        let mut cache = PromptCache::new(config(budget), &g).unwrap();
        for _ in 0..2 {
            request(&mut cache, &mut g, &big);
            cache.flush();
        }
        // The big context was not written, and the small one's file is still there.
        assert_eq!(saved_files(&dir), [file]);
    }

    #[test]
    fn contexts_saved_to_disk_survive_a_restart() {
        let dir = TempDir::new("prompt-cache-restart");
        let m = model(3);
        let a = conversation(1, &[&[5, 6, 7]]);
        let mut first = Generator::with_cache(&m, CONTEXT, DType::F32).unwrap();
        let mut cache = PromptCache::new(on_disk(&dir), &first).unwrap();
        request(&mut cache, &mut first, &a);
        cache.flush();
        // A new process: a new generator and cache over the same directory.
        let mut g = Generator::with_cache(&m, CONTEXT, DType::F32).unwrap();
        let mut cache = PromptCache::new(on_disk(&dir), &g).unwrap();
        assert!(cache.describe().contains("1 files"), "{}", cache.describe());
        let a2 = conversation(1, &[&[5, 6, 7], &[3]]);
        assert_eq!(request(&mut cache, &mut g, &a2), hit(a.len() - 2, CacheHit::Disk));
        // The restored state is the one saved: the same logits as the first generator's.
        let mut fresh = Generator::with_cache(&m, CONTEXT, DType::F32).unwrap();
        let mut cache = PromptCache::new(on_disk(&dir), &fresh).unwrap();
        let n = cache.resume(&mut fresh, &a2, &[]).tokens;
        assert_eq!(first.resume_from(&a2), n);
        assert_eq!(fresh.feed(&a2[n..]).unwrap(), first.feed(&a2[n..]).unwrap());
        // Another conversation on the same system prompt starts from the file too.
        let b = conversation(1, &[&[8, 8]]);
        let mut g = Generator::with_cache(&m, CONTEXT, DType::F32).unwrap();
        let mut cache = PromptCache::new(on_disk(&dir), &g).unwrap();
        assert_eq!(request(&mut cache, &mut g, &b), hit(41, CacheHit::Disk));
    }

    #[test]
    fn files_of_another_model_or_cache_type_are_refused() {
        let dir = TempDir::new("prompt-cache-mismatch");
        let (m, other) = (model(4), model(5));
        let a = conversation(1, &[&[5, 6, 7]]);
        let mut g = Generator::with_cache(&m, CONTEXT, DType::F32).unwrap();
        let mut cache = PromptCache::new(on_disk(&dir), &g).unwrap();
        request(&mut cache, &mut g, &a);
        cache.flush();
        for (model, dtype) in [(&other, DType::F32), (&m, DType::F16)] {
            let mut g = Generator::with_cache(model, CONTEXT, dtype).unwrap();
            let mut cache = PromptCache::new(on_disk(&dir), &g).unwrap();
            assert_eq!(cache.resume(&mut g, &a, &[]).hit, CacheHit::Miss, "{dtype}");
        }
        // Even when the file is found, its record must match the model.
        let f = file::ContextFile::open(&saved_files(&dir)[0]).unwrap();
        let g16 = Generator::with_cache(&m, CONTEXT, DType::F16).unwrap();
        let keys = [
            ModelKey { fingerprint: other.fingerprint(), shape: g.cache.shape() },
            ModelKey { fingerprint: m.fingerprint(), shape: g16.cache.shape() },
        ];
        for key in keys {
            assert!(f.read(&a, &[], &[key]).err().unwrap().to_string().contains("another model"));
        }
        assert!(f.read(&a, &[], &[ModelKey { fingerprint: m.fingerprint(), shape: g.cache.shape() }]).is_ok());
    }

    #[test]
    fn corrupt_files_are_deleted_and_never_used() {
        let m = model(6);
        let a = conversation(1, &[&[5, 6, 7]]);
        let a2 = conversation(1, &[&[5, 6, 7], &[3]]);
        // Flip a byte of the keys and values, then of the header.
        for corrupt_header in [false, true] {
            let dir = TempDir::new(&format!("prompt-cache-corrupt-{corrupt_header}"));
            let mut g = Generator::with_cache(&m, CONTEXT, DType::F32).unwrap();
            let mut cache = PromptCache::new(on_disk(&dir), &g).unwrap();
            request(&mut cache, &mut g, &a);
            cache.flush();
            let path = saved_files(&dir).remove(0);
            let mut bytes = std::fs::read(&path).unwrap();
            let at = if corrupt_header { bytes.len() - 40 } else { 100 };
            bytes[at] ^= 0x10;
            std::fs::write(&path, bytes).unwrap();
            let mut g = Generator::with_cache(&m, CONTEXT, DType::F32).unwrap();
            let mut cache = PromptCache::new(on_disk(&dir), &g).unwrap();
            assert_eq!(request(&mut cache, &mut g, &a2).hit, CacheHit::Miss, "header {corrupt_header}");
            assert!(!path.exists(), "header {corrupt_header}");
        }
    }
}

//! Prompt caching across interleaved conversations, memory budgets, files
//! on disk and restarts.

use super::*;
use crate::dtype::DType;
use crate::inference::{GenerationConfig, SamplingConfig};
use crate::models::{Transformer, TransformerConfig};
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
    let config =
        |max_bytes| PromptCacheConfig { disk: Some(DiskConfig { dir: dir.path().to_path_buf(), max_bytes, min_tokens: 16 }), ..memory(2) };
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

/// A model whose context can be cut anywhere, unlike that of the hybrid [`model`].
fn dense_model(seed: u64) -> Transformer {
    crate::rng::manual_seed(seed);
    Transformer::new(TransformerConfig::new(20, 32, 2, 4, 2, CONTEXT)).unwrap()
}

/// Resume `ids` and cancel the request after `calls` reports of progress.
fn cancel(cache: &mut PromptCache, g: &mut Generator<'_>, ids: &[u32], mut calls: usize) -> Resumed {
    let resumed = cache.resume(g, ids, &[]);
    g.set_prefill_hook(Box::new(move |_, _| {
        calls -= 1;
        calls > 0
    }));
    let e = g.generate(&ids[resumed.tokens..], &cfg(), |_| true).unwrap_err();
    assert!(matches!(e, crate::TritError::Cancelled), "{e}");
    g.take_prefill_hook();
    cache.cancelled(g, ids.len());
    resumed
}

#[test]
fn cancelled_requests_leave_the_other_contexts_alone() {
    let models = [model(13), dense_model(13)];
    for (m, slots) in models.iter().flat_map(|m| [(m, 1), (m, 4)]) {
        let mut g = Generator::with_cache(m, CONTEXT, DType::F32).unwrap();
        let mut cache = PromptCache::new(memory(slots), &g).unwrap();
        // `b` is saved, `a` is live after a second turn, with a full set of checkpoints.
        let (a, b) = (conversation(1, &[&[5, 6], &[7], &[8], &[9]]), conversation(2, &[&[8, 9]]));
        request(&mut cache, &mut g, &b);
        request(&mut cache, &mut g, &a);
        assert_eq!((cache.len(), g.cache.checkpoints().count()), (1, 4));
        // Requests carrying `a` on, cancelled at any point of their prompts.
        let a2 = [&a[..a.len() - 2], &[MARKER, 3, 3, MARKER, 4, 4, MARKER, 5, 5, MARKER, 6, MARKER, 2]].concat();
        for calls in 1..=2 {
            assert_eq!(cancel(&mut cache, &mut g, &[&a2[..], &[MARKER, calls as u32, MARKER, 2]].concat(), calls).hit, CacheHit::Live);
        }
        assert_eq!(cache.len(), 1);
        // Another conversation: only what was live before is saved for it.
        let c = conversation(3, &[&[4; 40]]);
        request(&mut cache, &mut g, &c);
        assert_eq!(cache.len(), 2.min(slots));
        assert_eq!(cache.slots.last().unwrap().context.tokens(), &a[..a.len() - 2]);
        assert_eq!(request(&mut cache, &mut g, &a2), hit(a.len() - 2, CacheHit::Memory));
    }
}

#[test]
fn a_prompt_cancelled_while_it_grows_costs_no_conversation_its_checkpoint() {
    for m in [model(16), dense_model(16)] {
        for checkpoints in [1, 2, 4] {
            let mut g = Generator::with_checkpoints(&m, CONTEXT, DType::F32, checkpoints).unwrap();
            let mut cache = PromptCache::new(memory(4), &g).unwrap();
            let a = conversation(1, &[&[5, 6], &[7], &[8], &[9]]);
            request(&mut cache, &mut g, &a);
            // Cancelled with more turns every time, each taking checkpoints of its own.
            let mut grown = a[..a.len() - 2].to_vec();
            for (turns, calls) in [(3, 3), (2, 2), (2, 1)] {
                grown.extend((0..turns).flat_map(|t| [MARKER, 3 + t, 3]));
                cancel(&mut cache, &mut g, &[&grown[..], &[MARKER, 2]].concat(), calls.min((checkpoints - 1).max(1)));
            }
            request(&mut cache, &mut g, &conversation(2, &[&[4; 40]]));
            assert_eq!(cache.slots[0].context.tokens(), &a[..a.len() - 2], "{checkpoints} checkpoints");
            assert_eq!(request(&mut cache, &mut g, &a), hit(a.len() - 2, CacheHit::Memory), "{checkpoints} checkpoints");
        }
    }
}

#[test]
fn a_retry_that_fails_before_its_prompt_leaves_the_cancelled_one_dead() {
    for m in [model(17), dense_model(17)] {
        let mut g = Generator::with_cache(&m, CONTEXT, DType::F32).unwrap();
        let mut cache = PromptCache::new(memory(1), &g).unwrap();
        let (a, dead) = (conversation(1, &[&[5, 6, 7]]), conversation(2, &[&[8; 50], &[9]]));
        request(&mut cache, &mut g, &a);
        cancel(&mut cache, &mut g, &dead, 2);
        for _ in 0..2 {
            assert_eq!(cache.resume(&mut g, &dead, &[]).hit, CacheHit::Live);
        }
        // Not saved in the place of the conversation before it.
        request(&mut cache, &mut g, &conversation(3, &[&[4; 40]]));
        assert_eq!(request(&mut cache, &mut g, &a), hit(a.len() - 2, CacheHit::Memory));
    }
}

#[test]
fn a_streak_of_cancelled_requests_saves_none_of_them() {
    let m = model(14);
    let mut g = Generator::with_cache(&m, CONTEXT, DType::F32).unwrap();
    let mut cache = PromptCache::new(memory(4), &g).unwrap();
    let a = conversation(1, &[&[5, 6, 7]]);
    request(&mut cache, &mut g, &a);
    for seed in 2..7 {
        assert_eq!(cancel(&mut cache, &mut g, &conversation(seed, &[&[8; 50], &[9]]), 2).tokens, 0);
    }
    assert_eq!(cache.len(), 1);
    // Sent again, the last one goes on from where it was cancelled, and
    // again; then nothing of it is dead any more.
    let last = conversation(6, &[&[8; 50], &[9]]);
    let first = cancel(&mut cache, &mut g, &last, 1);
    assert_eq!(first, hit(last.len() - 4, CacheHit::Live));
    assert_eq!(request(&mut cache, &mut g, &last), hit(last.len() - 2, CacheHit::Live));
    let next = conversation(1, &[&[5, 6, 7], &[3]]);
    assert_eq!(request(&mut cache, &mut g, &next), hit(a.len() - 2, CacheHit::Memory));
    assert_eq!(cache.len(), 1);
    assert_eq!(cache.slots[0].context.tokens(), &last[..last.len() - 2]);
}

#[test]
fn a_saved_context_taken_by_a_cancelled_request_is_saved_again() {
    let m = model(15);
    let mut g = Generator::with_cache(&m, CONTEXT, DType::F32).unwrap();
    let mut cache = PromptCache::new(memory(4), &g).unwrap();
    let (a, b) = (conversation(1, &[&[5, 6, 7]]), conversation(2, &[&[8, 9]]));
    request(&mut cache, &mut g, &a);
    request(&mut cache, &mut g, &b);
    let resend = |turn: &[u32]| [&a[..a.len() - 2], &[MARKER], turn, &[MARKER, 4, MARKER, 2]].concat();
    // Taken out of memory, since the live context carries on all of it.
    assert_eq!(cancel(&mut cache, &mut g, &resend(&[3; 40]), 1), hit(a.len() - 2, CacheHit::Memory));
    assert_eq!(cache.len(), 1);
    let b2 = conversation(2, &[&[8, 9], &[1]]);
    assert_eq!(request(&mut cache, &mut g, &b2), hit(b.len() - 2, CacheHit::Memory));
    assert_eq!(request(&mut cache, &mut g, &resend(&[7])), hit(a.len() - 2, CacheHit::Memory));
}

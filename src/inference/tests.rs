//! Generation tests: cache reuse, prefix resumption, checkpoints, saved
//! contexts and sampling settings.

use super::*;
use crate::data::Tokens;
use crate::dtype::DType;
use crate::models::{Transformer, TransformerConfig};
use crate::nn::Module;

fn model() -> Transformer {
    crate::rng::manual_seed(5);
    Transformer::new(TransformerConfig::new(20, 16, 1, 2, 1, 64)).unwrap()
}

#[test]
fn greedy_generation_matches_full_forward() {
    let m = model();
    let prompt = [3u32, 1, 4, 1, 5];
    let cfg = GenerationConfig { max_new_tokens: 6, sampling: SamplingConfig::greedy(), ..Default::default() };
    let mut g = Generator::with_cache(&m, 64, DType::F32).unwrap();
    let gen = g.generate(&prompt, &cfg, |_| true).unwrap();
    assert_eq!(gen.tokens.len(), 6);

    let mut seq = prompt.to_vec();
    crate::tensor::no_grad(|| {
        for &t in &gen.tokens {
            let logits = m.forward(&Tokens::single(&seq), None);
            let v = m.config().vocab_size;
            let last = &logits.data()[(seq.len() - 1) * v..];
            assert_eq!(argmax(last), t);
            seq.push(t);
        }
    });
    assert!(m.parameters().iter().all(|p| p.grad().is_none()));
}

#[test]
fn chat_continuation_reuses_cache() {
    let m = model();
    let cfg = GenerationConfig { max_new_tokens: 3, sampling: SamplingConfig::greedy(), ..Default::default() };
    let mut a = Generator::new(&m, 64).unwrap();
    let first = a.generate(&[1, 2, 3], &cfg, |_| true).unwrap();
    let second = a.generate(&[7], &cfg, |_| true).unwrap();

    let mut b = Generator::new(&m, 64).unwrap();
    let mut replay = vec![1, 2, 3];
    replay.extend(&first.tokens);
    replay.push(7);
    let again = b.generate(&replay, &cfg, |_| true).unwrap();
    assert_eq!(second.tokens, again.tokens);
    assert_eq!(a.history().len(), replay.len() + 3);
}

#[test]
fn prefix_reuse_matches_fresh_generation() {
    let m = model();
    let cfg = GenerationConfig { max_new_tokens: 4, sampling: SamplingConfig::greedy(), ..Default::default() };
    let fresh = |prompt: &[u32]| Generator::with_cache(&m, 64, DType::F32).unwrap().generate(prompt, &cfg, |_| true).unwrap().tokens;
    let mut g = Generator::with_cache(&m, 64, DType::F32).unwrap();
    let first = g.generate(&[3, 1, 4, 1, 5], &cfg, |_| true).unwrap();

    // The next request resends the conversation plus a new turn,
    // a diverging edit, and a prompt fully contained in the history.
    let mut resent = vec![3, 1, 4, 1, 5];
    resent.extend(&first.tokens);
    resent.extend([9, 2, 6]);
    let cases: [(&[u32], usize); 3] = [(&resent, 9), (&[3, 1, 7, 7], 2), (&[3, 1], 1)];
    for (prompt, reused) in cases {
        let n = g.resume_from(prompt);
        assert_eq!(n, reused, "prompt {prompt:?}");
        assert_eq!(g.history(), &prompt[..n]);
        let tokens = g.generate(&prompt[n..], &cfg, |_| true).unwrap().tokens;
        assert_eq!(tokens, fresh(prompt), "prompt {prompt:?}");
    }
    assert_eq!(g.resume_from(&[]), 0);
    assert!(g.history().is_empty());
}

#[test]
fn hybrid_models_resume_before_the_last_turn_marker() {
    crate::rng::manual_seed(9);
    let m = Transformer::new(crate::testing::tiny_hybrid_config(20, 64)).unwrap();
    let marker = 19;
    let greedy = GenerationConfig { max_new_tokens: 3, sampling: SamplingConfig::greedy(), ..Default::default() };
    let marked = GenerationConfig { checkpoint_before: Some(marker), ..greedy.clone() };
    let fresh = |prompt: &[u32]| Generator::with_cache(&m, 64, DType::F32).unwrap().generate(prompt, &greedy, |_| true).unwrap().tokens;
    // The first request ends with the reply header `marker, 4, 8`; the
    // resent conversation renders that header differently. Without the
    // marker the checkpoint sits before the last prompt token.
    let first = [3, 1, marker, 2, 6, marker, 4, 8];
    let resent = [3, 1, marker, 2, 6, marker, 4, 5, 7, marker, 4, 8];
    for (cfg, reused) in [(&marked, 5), (&greedy, 7)] {
        let mut g = Generator::with_cache(&m, 64, DType::F32).unwrap();
        g.generate(&first, cfg, |_| true).unwrap();
        assert_eq!(g.resume_from(&first), if cfg.checkpoint_before.is_some() { 5 } else { first.len() - 1 }, "identical resend");
        let mut g = Generator::with_cache(&m, 64, DType::F32).unwrap();
        g.generate(&first, cfg, |_| true).unwrap();
        assert_eq!(g.resume_from(&resent), reused);
        assert_eq!(g.generate(&resent[reused..], cfg, |_| true).unwrap().tokens, fresh(&resent));
    }
}

#[test]
fn hybrid_models_resume_from_every_kept_turn_boundary() {
    crate::rng::manual_seed(10);
    let m = Transformer::new(crate::testing::tiny_hybrid_config(20, 128)).unwrap();
    let marker = 19;
    let cfg =
        GenerationConfig { max_new_tokens: 3, sampling: SamplingConfig::greedy(), checkpoint_before: Some(marker), ..Default::default() };
    let fresh = |prompt: &[u32]| Generator::with_cache(&m, 128, DType::F32).unwrap().generate(prompt, &cfg, |_| true).unwrap().tokens;
    // A system turn and six more, the last the reply header.
    let turn = |t: u32| [marker, t, t + 1, t + 2, t + 3];
    let prompt: Vec<u32> = (0..7).flat_map(|t| turn(1 + 2 * t)).collect();
    let boundary = |t: usize| 5 * t;
    let mut g = Generator::with_cache(&m, 128, DType::F32).unwrap();
    g.generate(&prompt, &cfg, |_| true).unwrap();
    // The first turn boundary (the end of the system turn) and the last three.
    assert_eq!(g.cache.checkpoints().collect::<Vec<_>>(), [boundary(1), boundary(4), boundary(5), boundary(6)]);
    // An edit inside a turn resumes from the latest kept boundary before it.
    for (edit, reused) in [(boundary(5) + 2, boundary(5)), (boundary(4) + 1, boundary(4)), (boundary(3) + 3, boundary(1)), (2, 0)] {
        let mut edited = prompt.clone();
        edited[edit] = 0;
        let mut g = Generator::with_cache(&m, 128, DType::F32).unwrap();
        g.generate(&prompt, &cfg, |_| true).unwrap();
        assert_eq!(g.resume_from(&edited), reused, "edit at {edit}");
        assert_eq!(g.generate(&edited[reused..], &cfg, |_| true).unwrap().tokens, fresh(&edited), "edit at {edit}");
    }
    // A cap of one keeps the latest boundary only.
    let mut g = Generator::with_checkpoints(&m, 128, DType::F32, 1).unwrap();
    g.generate(&prompt, &cfg, |_| true).unwrap();
    assert_eq!(g.cache.checkpoints().collect::<Vec<_>>(), [boundary(6)]);
}

#[test]
fn the_memory_check_counts_the_checkpoints_kept() {
    let m = Transformer::new(crate::testing::tiny_hybrid_config(20, 64)).unwrap();
    for n in [1, 4, 16] {
        let g = Generator::with_checkpoints(&m, 64, DType::F32, n).unwrap();
        assert_eq!((g.max_checkpoints(), g.cache_bytes() as u64), (n, m.config().kv_cache_bytes(1, 64, DType::F32, n)));
    }
}

#[test]
fn saved_contexts_restore_the_same_state() {
    for hybrid in [false, true] {
        crate::rng::manual_seed(11);
        let config = if hybrid { crate::testing::tiny_hybrid_config(20, 64) } else { TransformerConfig::new(20, 16, 2, 2, 1, 64) };
        let m = Transformer::new(config).unwrap();
        let cfg =
            GenerationConfig { max_new_tokens: 4, sampling: SamplingConfig::greedy(), checkpoint_before: Some(19), ..Default::default() };
        let first = [19, 3, 1, 4, 19, 1, 5, 9, 19, 2];
        let mut a = Generator::with_cache(&m, 64, DType::F32).unwrap();
        a.generate(&first, &cfg, |_| true).unwrap();
        let saved = a.save_context();
        // Up to the reply header, where the checkpoints end.
        assert_eq!(saved.tokens(), &first[..8]);
        // The resent conversation renders the reply turn differently.
        let mut next = first[..8].to_vec();
        next.extend([7, 19, 6, 19, 2]);
        let mut b = Generator::with_cache(&m, 64, DType::F32).unwrap();
        assert_eq!(b.load_context(&saved, &next, &[]).unwrap(), 8);
        assert_eq!((a.resume_from(&next), b.resume_from(&next)), (8, 8));
        let logits = a.feed(&next[8..]).unwrap();
        assert_eq!(logits, b.feed(&next[8..]).unwrap(), "hybrid {hybrid}");
        // As into a cache keeping a single checkpoint, the one resumed from.
        let mut c = Generator::with_checkpoints(&m, 64, DType::F32, 1).unwrap();
        assert_eq!(c.load_context(&saved, &next, &[]).unwrap(), 8);
        assert_eq!(c.cache.checkpoints().collect::<Vec<_>>(), [8]);
        assert_eq!(c.feed(&next[8..]).unwrap(), logits, "hybrid {hybrid}");
        // A cache of another shape refuses the context and keeps its own.
        let mut other = Generator::with_cache(&m, 64, DType::F16).unwrap();
        other.feed(&[1, 2, 3]).unwrap();
        assert!(other.load_context(&saved, &next, &[]).is_err());
        assert_eq!(other.history(), [1, 2, 3]);
    }
}

#[test]
fn text_generation_stops_when_callback_declines() {
    let m = model();
    let tok = crate::tokenizer::CharTokenizer::from_text("abcdefghijklmnopqr");
    let cfg = GenerationConfig { max_new_tokens: 10, sampling: SamplingConfig::greedy(), ..Default::default() };
    let mut g = Generator::new(&m, 64).unwrap();
    let mut calls = 0;
    let out = g
        .generate_text_while(&tok, &[3, 4], &cfg, &[], |_| {
            calls += 1;
            false
        })
        .unwrap();
    assert_eq!((calls, out.generation.stop, out.generation.tokens.len()), (1, StopReason::Callback, 1));

    // Text held back for a stop string that never completed is streamed at the end.
    g.reset();
    let mut streamed = String::new();
    let stops = ["never seen in the output".to_string()];
    let out = g.generate_text(&tok, &[3, 4], &cfg, &stops, |piece| streamed.push_str(piece)).unwrap();
    assert_eq!(out.generation.stop, StopReason::MaxTokens);
    assert_eq!(streamed, out.text);
    assert_eq!(streamed.chars().count(), 10);
}

#[test]
fn context_sizing() {
    let cfg = GenerationConfig { max_new_tokens: 10, ..Default::default() };
    assert_eq!(cfg.context_for(5, 64).unwrap(), 15);
    assert_eq!(cfg.context_for(60, 64).unwrap(), 64);
    assert!(cfg.context_for(64, 64).is_err());
    // A limit on new tokens past the context means "up to the context".
    let unbounded = GenerationConfig { max_new_tokens: usize::MAX, ..Default::default() };
    assert_eq!(unbounded.context_for(5, 64).unwrap(), 64);
    assert!(unbounded.context_for(64, 64).is_err());
    // Without new tokens the prompt may fill the context, but not exceed it.
    let none = GenerationConfig { max_new_tokens: 0, ..Default::default() };
    assert_eq!(none.context_for(64, 64).unwrap(), 64);
    assert!(none.context_for(65, 64).unwrap_err().to_string().contains("prompt of 65 tokens exceeds the context of 64"));
}

#[test]
fn context_overflow_is_reported() {
    let m = model();
    let mut g = Generator::new(&m, 4).unwrap();
    assert!(g.feed(&[1, 2, 3, 4, 5]).is_err());
}

#[test]
fn invalid_settings_are_refused() {
    let d = SamplingConfig::DEFAULT;
    d.validate().unwrap();
    SamplingConfig { temperature: 0.0, top_p: 0.0, min_p: 1.0, ..SamplingConfig::greedy() }.validate().unwrap();
    for bad in [
        SamplingConfig { temperature: -1.0, ..d.clone() },
        SamplingConfig { temperature: f32::NAN, ..d.clone() },
        SamplingConfig { temperature: f32::INFINITY, ..d.clone() },
        SamplingConfig { top_p: 1.5, ..d.clone() },
        SamplingConfig { top_p: f32::NAN, ..d.clone() },
        SamplingConfig { min_p: -0.1, ..d.clone() },
        SamplingConfig { repetition_penalty: 0.0, ..d.clone() },
        SamplingConfig { repetition_penalty: f32::NAN, ..d.clone() },
        SamplingConfig { repetition_penalty: f32::INFINITY, ..d.clone() },
    ] {
        assert!(bad.validate().is_err(), "{bad:?}");
    }
    let err = d.with_overrides(&serde_json::json!({ "repeat_penalty": 0 })).unwrap_err().to_string();
    assert!(err.contains("must be a number > 0, not 0"), "{err}");
    assert!(d.with_overrides(&serde_json::json!({ "top_p": 5 })).is_err());
    // -1 means "unset" only where it cannot be a value: not for top_p or min_p.
    for key in ["top_p", "min_p"] {
        let err = d.with_overrides(&serde_json::json!({ key: -1 })).unwrap_err().to_string();
        assert!(err.contains(&format!("'{key}' must be between 0 and 1, not -1")), "{err}");
    }
}

//! Generation tests: cache reuse, prefix resumption, checkpoints and saved contexts.

use super::*;
use crate::data::Tokens;
use crate::dtype::DType;
use crate::models::{Transformer, TransformerConfig};
use crate::nn::Module;
use crate::tokenizer::Tokenizer;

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
fn rewinding_gives_the_context_of_a_fresh_generator() {
    for hybrid in [false, true] {
        crate::rng::manual_seed(12);
        let config = if hybrid { crate::testing::tiny_hybrid_config(20, 64) } else { TransformerConfig::new(20, 16, 2, 2, 1, 64) };
        let m = Transformer::new(config).unwrap();
        let cfg = GenerationConfig { max_new_tokens: 6, sampling: SamplingConfig::greedy(), ..Default::default() };
        let prompt = [3, 1, 4, 1, 5];
        let fresh = |ids: &[u32]| Generator::with_cache(&m, 64, DType::F32).unwrap().generate(ids, &cfg, |_| true).unwrap().tokens;
        // Into the reply, to its start, into the prompt, and nowhere.
        for len in [8, 5, 2, 11] {
            let mut g = Generator::with_cache(&m, 64, DType::F32).unwrap();
            g.generate(&prompt, &cfg, |_| true).unwrap();
            let full = g.history().to_vec();
            g.rewind(len).unwrap();
            assert_eq!(g.history(), &full[..len]);
            let next = g.generate(&[7, 2], &cfg, |_| true).unwrap().tokens;
            assert_eq!(next, fresh(&[&full[..len], &[7, 2]].concat()), "hybrid {hybrid}, length {len}");
        }
    }
}

/// Lowercase letters, with no known completion.
struct Letters;

impl Constraint for Letters {
    fn allows(&self, bytes: &[u8]) -> bool {
        bytes.iter().all(u8::is_ascii_lowercase)
    }

    fn advance(&mut self, _: &[u8]) {}

    fn can_end(&self) -> bool {
        false
    }
}

#[test]
fn guided_generation_within_a_small_budget() {
    let tok = crate::tokenizer::CharTokenizer::from_text("{}\":, abcxyzгород");
    crate::rng::manual_seed(13);
    let m = Transformer::new(TransformerConfig::new(tok.vocab_size(), 16, 1, 2, 1, 64)).unwrap();
    let cfg = GenerationConfig { max_new_tokens: 30, sampling: SamplingConfig::greedy(), eos_id: tok.eos_id(), ..Default::default() };
    // A required non-ASCII key: the output is closed in time.
    let schema = serde_json::json!({ "type": "object", "properties": { "город": { "type": "string" } }, "required": ["город"] });
    let mut json = JsonMachine::new(std::sync::Arc::new(Schema::compile(&schema).unwrap()));
    let out = Generator::new(&m, 64).unwrap().generate_text_guided(&tok, &tok.encode("a"), &cfg, &[], Some(&mut json), |_| true).unwrap();
    let v: serde_json::Value = serde_json::from_str(&out.text).unwrap_or_else(|e| panic!("{e}: {}", out.text));
    assert!(v["город"].is_string(), "{v}");
    // A constraint without a known completion is not closed, but not masked either.
    let out =
        Generator::new(&m, 64).unwrap().generate_text_guided(&tok, &tok.encode("a"), &cfg, &[], Some(&mut Letters), |_| true).unwrap();
    assert_eq!(out.generation.stop, StopReason::MaxTokens);
    assert!(out.text.len() == 30 && out.text.bytes().all(|b| b.is_ascii_lowercase()), "{}", out.text);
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
fn logprobs_follow_the_model_distribution() {
    // Probabilities 0.2, 0.6, 0.2: ties list the lower token first.
    let lp = TokenLogprob::of(&[0.0, 3f32.ln(), 0.0], 2, 2);
    assert!((lp.logprob - 0.2f32.ln()).abs() < 1e-6);
    assert_eq!(lp.top.iter().map(|t| t.0).collect::<Vec<_>>(), [1, 0]);
    assert!((lp.top[0].1 - 0.6f32.ln()).abs() < 1e-6);
    let m = model();
    let cfg = GenerationConfig { max_new_tokens: 5, sampling: SamplingConfig::greedy(), logprobs: Some(3), ..Default::default() };
    let g = Generator::new(&m, 64).unwrap().generate(&[1, 2, 3], &cfg, |_| true).unwrap();
    assert_eq!(g.logprobs.len(), g.tokens.len());
    for (&t, lp) in g.tokens.iter().zip(&g.logprobs) {
        // Greedy decoding picks the most likely token.
        assert_eq!((lp.token, lp.top.len(), lp.top[0]), (t, 3, (t, lp.logprob)));
        assert!(lp.top.windows(2).all(|w| w[0].1 >= w[1].1) && lp.logprob < 0.0);
    }
    let plain = Generator::new(&m, 64).unwrap().generate(&[1, 2, 3], &GenerationConfig { logprobs: None, ..cfg }, |_| true).unwrap();
    assert_eq!((plain.tokens, plain.logprobs), (g.tokens, Vec::new()));
}

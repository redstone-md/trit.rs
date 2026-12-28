//! Samples decoded as rows of a batch match batch-1 generation bit for bit.

use std::sync::Arc;

use super::compaction;
use crate::dtype::DType;
use crate::inference::{
    Generation, GenerationConfig, Generator, JsonMachine, SamplingConfig, Schema, SpeculationConfig, Speculator, StopReason, TextGeneration,
};
use crate::memory::MemoryBudget;
use crate::models::{Transformer, TransformerConfig};
use crate::tokenizer::{CharTokenizer, Tokenizer};
use crate::TritError;

fn model(config: TransformerConfig, seed: u64) -> Transformer {
    crate::rng::manual_seed(seed);
    Transformer::new(config).unwrap()
}

/// Sampling that ends samples at different lengths: `eos` is likely enough.
fn sampled(max_new_tokens: usize, eos: u32, seed: u64) -> GenerationConfig {
    let sampling = SamplingConfig { temperature: 1.2, top_k: 0, top_p: 0.97, min_p: 0.0, seed: Some(seed), ..SamplingConfig::DEFAULT };
    GenerationConfig { max_new_tokens, sampling, eos_id: Some(eos), logprobs: Some(3), ..Default::default() }
}

/// What batch-1 decoding draws for sample `i`: a fresh generator over `m`.
fn reference(m: &Transformer, context: usize, dtype: DType, prompt: &[u32], cfg: &GenerationConfig, i: usize) -> Generation {
    let cfg = GenerationConfig { sampling: cfg.sampling.for_sample(i), ..cfg.clone() };
    Generator::with_cache(m, context, dtype).unwrap().generate(prompt, &cfg, |_| true).unwrap()
}

fn assert_same(got: &[Generation], want: impl Fn(usize) -> Generation, what: &str) {
    for (i, got) in got.iter().enumerate() {
        let want = want(i);
        assert_eq!((&got.tokens, got.stop), (&want.tokens, want.stop), "{what}, sample {i}");
        assert_eq!(got.logprobs, want.logprobs, "{what}, sample {i}");
    }
}

/// Text, tokens, stop and log-probabilities of `got` and `want` are equal.
fn assert_same_text(got: &TextGeneration, want: &TextGeneration, what: &str) {
    let (g, w) = (&got.generation, &want.generation);
    assert_eq!((&got.text, &g.tokens, g.stop), (&want.text, &w.tokens, w.stop), "{what}");
    assert_eq!(g.logprobs, w.logprobs, "{what}");
}

fn with_threads<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(f)
}

#[test]
fn rows_match_batch_one_generation_at_one_and_four_threads() {
    let m = model(TransformerConfig::new(11, 32, 2, 4, 2, 64), 3);
    let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6];
    for threads in [1, 4] {
        for (dtype, seed) in [(DType::F32, 1), (DType::F16, 2)] {
            let cfg = sampled(14, 7, seed);
            let got = with_threads(threads, || Generator::with_cache(&m, 64, dtype).unwrap().sample_n(&prompt, &cfg, 7).unwrap());
            let what = format!("{threads} threads, {dtype}");
            assert_same(&got, |i| with_threads(threads, || reference(&m, 64, dtype, &prompt, &cfg, i)), &what);
            // Rows ended at different times, so that the batch shrank.
            let lengths: Vec<usize> = got.iter().map(|g| g.tokens.len()).collect();
            assert!(
                got.iter().any(|g| g.stop == StopReason::StopToken) && got.iter().any(|g| g.stop == StopReason::MaxTokens),
                "{lengths:?}"
            );
            assert!(lengths.iter().filter(|&&n| n < 8).count() >= 3, "{what}: {lengths:?}");
        }
    }
}

#[test]
fn constrained_rows_match_constrained_generation() {
    let tok = CharTokenizer::from_text("{}[]\":,. 0123456789abcdetrufnls");
    let schema = Arc::new(Schema::compile(&serde_json::json!({ "type": "object" })).unwrap());
    let m = model(TransformerConfig::new(tok.vocab_size(), 32, 2, 4, 2, 128), 5);
    let prompt = tok.encode("{\"a\": 1, \"b\": [1, 2]} {\"a\": ");
    let cfg = sampled(24, 0, 11);
    let stops = ["]".to_string()];
    for threads in [1, 4] {
        let template = JsonMachine::new(schema.clone());
        // Every sample's text so far, and the log-probabilities that came with it.
        let mut streamed = vec![(String::new(), Vec::new()); 5];
        let got = with_threads(threads, || {
            let mut g = Generator::with_cache(&m, 128, DType::F32).unwrap();
            g.sample_n_text(&tok, &prompt, &cfg, 5, &stops, Some(&template), None, |i, piece, logprobs| {
                // The text so far is spelled by the tokens whose log-probabilities come with it.
                let (text, last) = &mut streamed[i];
                text.push_str(piece);
                let ids: Vec<u32> = logprobs.iter().map(|l| l.token).collect();
                assert!(String::from_utf8_lossy(&tok.decode_bytes(&ids)).starts_with(text.as_str()), "{text:?}");
                assert!(logprobs.starts_with(last));
                *last = logprobs.to_vec();
                true
            })
            .unwrap()
        });
        for (i, got) in got.iter().enumerate() {
            let (text, last) = &streamed[i];
            assert!(text == &got.text && got.generation.logprobs.starts_with(last), "sample {i}");
            let want = with_threads(threads, || {
                let mut g = Generator::with_cache(&m, 128, DType::F32).unwrap();
                let mut machine = template.clone();
                let cfg = GenerationConfig { sampling: cfg.sampling.for_sample(i), ..cfg.clone() };
                g.generate_text_guided(&tok, &prompt, &cfg, &stops, Some(&mut machine), |_| true).unwrap()
            });
            assert_eq!(
                (&got.text, &got.generation.tokens, got.generation.stop),
                (&want.text, &want.generation.tokens, want.generation.stop)
            );
            assert_eq!(got.generation.logprobs, want.generation.logprobs, "sample {i}");
        }
        assert!(got.iter().map(|g| &g.text).collect::<std::collections::HashSet<_>>().len() > 1, "samples differ");
    }
}

#[test]
fn text_samples_stream_and_stop_separately() {
    let tok = CharTokenizer::from_text("abcdefgh ");
    let m = model(TransformerConfig::new(tok.vocab_size(), 32, 2, 4, 2, 64), 8);
    let prompt = tok.encode("abc abd");
    let cfg = GenerationConfig { logprobs: None, eos_id: None, ..sampled(12, 0, 4) };
    let stops = ["e".to_string()];
    let mut streamed = vec![String::new(); 4];
    // Sample 2 declines after its first piece.
    let mut g = Generator::with_cache(&m, 64, DType::F32).unwrap();
    let got = g
        .sample_n_text(&tok, &prompt, &cfg, 4, &stops, None, None, |i, piece, _| {
            streamed[i].push_str(piece);
            i != 2
        })
        .unwrap();
    for (i, got) in got.iter().enumerate() {
        let mut fresh = Generator::with_cache(&m, 64, DType::F32).unwrap();
        let cfg = GenerationConfig { sampling: cfg.sampling.for_sample(i), ..cfg.clone() };
        let want = fresh.generate_text_while(&tok, &prompt, &cfg, &stops, |_| i != 2).unwrap();
        assert_eq!((&got.text, &got.generation.tokens, got.generation.stop), (&want.text, &want.generation.tokens, want.generation.stop));
        assert!(got.text.starts_with(&streamed[i]) && !got.text.contains('e'), "sample {i}");
    }
    assert_eq!(got[2].generation.stop, StopReason::Callback);
    // The context ends at the prompt, ready for the next turn.
    assert_eq!(g.history(), &prompt[..]);
}

#[test]
fn rows_drawn_with_their_own_settings_match_generate_text() {
    let tok = CharTokenizer::from_text("abcdefgh ");
    let m = model(TransformerConfig::new(tok.vocab_size(), 32, 2, 4, 2, 64), 8);
    let prompt = tok.encode("abc abd");
    let cfg = GenerationConfig { logprobs: Some(2), ..sampled(12, 0, 0) };
    let stops = ["e".to_string()];
    let seeded = |seed, temperature| SamplingConfig { temperature, top_k: 0, seed: Some(seed), ..SamplingConfig::DEFAULT };
    // Greedy beside seeded samples, the filters of `trit improve`'s rollouts, a repeated setting and a penalty.
    let rollouts = SamplingConfig { temperature: 0.7, top_k: 0, top_p: 0.95, min_p: 0.05, seed: Some(9), ..SamplingConfig::DEFAULT };
    let penalized = SamplingConfig { repetition_penalty: 1.3, ..SamplingConfig::greedy() };
    let counted =
        SamplingConfig { presence_penalty: 0.5, frequency_penalty: 0.4, logit_bias: vec![(1, 2.0), (3, -100.0)], ..seeded(3, 1.1) };
    let samplings = [SamplingConfig::greedy(), seeded(7, 1.2), rollouts, seeded(7, 1.2), penalized, counted];
    for threads in [1, 4] {
        for dtype in [DType::F32, DType::F16] {
            let what = format!("{threads} threads, {dtype}");
            let got = with_threads(threads, || {
                let mut g = Generator::with_cache(&m, 64, dtype).unwrap();
                g.sample_each_text(&tok, &prompt, &cfg, &samplings, &stops, None, None, |_, _, _| true).unwrap()
            });
            for (i, (got, sampling)) in got.iter().zip(&samplings).enumerate() {
                let cfg = GenerationConfig { sampling: sampling.clone(), ..cfg.clone() };
                let mut fresh = Generator::with_cache(&m, 64, dtype).unwrap();
                let want = with_threads(threads, || fresh.generate_text(&tok, &prompt, &cfg, &stops, |_| {}).unwrap());
                assert_same_text(got, &want, &format!("{what}, sample {i}"));
            }
            assert_same_text(&got[1], &got[3], &format!("{what}: the same settings draw the same sample"));
            let ends: Vec<StopReason> = got.iter().map(|g| g.generation.stop).collect();
            let early = ends.iter().any(|s| matches!(s, StopReason::StopToken | StopReason::Callback));
            assert!(early && ends.contains(&StopReason::MaxTokens), "{what}: {ends:?}");
        }
    }
}

#[test]
fn one_sampling_is_generate_text() {
    let tok = CharTokenizer::from_text("abcdefgh ");
    let m = model(TransformerConfig::new(tok.vocab_size(), 32, 2, 4, 2, 64), 8);
    let prompt = tok.encode("abc abd");
    let cfg = sampled(12, 0, 0);
    let sampling = SamplingConfig { seed: Some(5), ..cfg.sampling.clone() };
    let stops = ["e".to_string()];
    let mut a = Generator::with_cache(&m, 64, DType::F32).unwrap();
    let mut b = Generator::with_cache(&m, 64, DType::F32).unwrap();
    let one = a.sample_each_text(&tok, &prompt, &cfg, std::slice::from_ref(&sampling), &stops, None, None, |_, _, _| true).unwrap();
    let plain = b.generate_text(&tok, &prompt, &GenerationConfig { sampling, ..cfg.clone() }, &stops, |_| {}).unwrap();
    assert_eq!(one.len(), 1);
    assert_same_text(&one[0], &plain, "one sampling");
    // The sample stays in the context, as after `generate_text`.
    assert_eq!(a.history(), b.history());
    assert!(a.sample_each_text(&tok, &[1], &cfg, &[], &stops, None, None, |_, _, _| true).unwrap().is_empty());
}

#[test]
fn samples_decoded_together_fit_the_budget_given() {
    let tok = CharTokenizer::from_text("abcdefgh ");
    let m = model(TransformerConfig::new(tok.vocab_size(), 32, 2, 4, 2, 64), 8);
    let (prompt, cfg) = (tok.encode("abc abd"), sampled(6, 0, 3));
    let texts = |g: &mut Generator, n: usize, budget: Option<&MemoryBudget>| {
        let mut pieces = 0;
        let got = g.sample_n_text(&tok, &prompt, &cfg, n, &[], None, budget, |_, _, _| (pieces += 1, true).1);
        (got.map(|samples| samples.into_iter().map(|s| (s.text, s.generation.tokens)).collect::<Vec<_>>()), pieces)
    };
    // A budget below the memory available refuses the samples, before any work.
    let mut g = Generator::with_cache(&m, 64, DType::F32).unwrap();
    let tight = MemoryBudget { total: 1, available: 1 };
    let (refused, pieces) = texts(&mut g, 3, Some(&tight));
    assert!(matches!(refused, Err(TritError::OutOfMemory { .. })) && pieces == 0, "{refused:?}");
    assert!(g.history().is_empty());
    // One above it is the bound instead, and the samples are those drawn without one.
    let roomy = MemoryBudget { total: u64::MAX, available: u64::MAX };
    let want = texts(&mut Generator::with_cache(&m, 64, DType::F32).unwrap(), 3, None).0.unwrap();
    assert_eq!(texts(&mut g, 3, Some(&roomy)).0.unwrap(), want);
    // A single sample needs no cache of its own.
    let mut g = Generator::with_cache(&m, 64, DType::F32).unwrap();
    assert_eq!(texts(&mut g, 1, Some(&tight)).0.unwrap()[..], want[..1]);
}

#[test]
fn one_sample_is_plain_generation() {
    let m = model(TransformerConfig::new(13, 32, 2, 4, 2, 64), 6);
    let cfg = sampled(10, 3, 21);
    let mut a = Generator::with_cache(&m, 64, DType::F32).unwrap();
    let mut b = Generator::with_cache(&m, 64, DType::F32).unwrap();
    let one = a.sample_n(&[1, 2, 3], &cfg, 1).unwrap();
    let plain = b.generate(&[1, 2, 3], &cfg, |_| true).unwrap();
    assert_same(&one, |_| plain.clone(), "one sample");
    // The sample stays in the context, as after `generate`.
    assert_eq!(a.history(), b.history());
    assert!(a.sample_n(&[4], &cfg, 0).unwrap().is_empty());
}

#[test]
fn statistics_add_up_and_count_the_prompt_once() {
    let m = model(TransformerConfig::new(13, 32, 2, 4, 2, 64), 6);
    let cfg = sampled(10, 3, 5);
    let got = Generator::with_cache(&m, 64, DType::F32).unwrap().sample_n(&[1, 2, 3, 4], &cfg, 5).unwrap();
    let total = crate::inference::GenerationStats::total(got.iter().map(|g| &g.stats));
    assert_eq!(total.prompt_tokens, 4);
    assert_eq!(total.generated_tokens, got.iter().map(|g| g.tokens.len()).sum::<usize>());
    assert!(got.iter().all(|g| g.logprobs.len() == g.tokens.len() && g.stats.decode_passes < g.tokens.len().max(1)));
}

#[test]
fn recurrent_and_speculative_generators_sample_one_after_another() {
    let tok_vocab = 20;
    let hybrid = model(crate::testing::tiny_hybrid_config(tok_vocab, 64), 9);
    let cfg = sampled(9, 2, 13);
    let prompt = [5u32, 6, 7, 8, 9, 10];
    let mut g = Generator::with_cache(&hybrid, 64, DType::F32).unwrap();
    assert!(!g.batches_samples());
    let got = g.sample_n(&prompt, &cfg, 3).unwrap();
    for (i, got) in got.iter().enumerate() {
        assert_eq!(got.tokens, reference(&hybrid, 64, DType::F32, &prompt, &cfg, i).tokens, "hybrid sample {i}");
    }
    // The context goes back to the prompt's last checkpoint.
    assert!(g.history().len() < prompt.len() && prompt.starts_with(g.history()));

    let attention = model(TransformerConfig::new(tok_vocab, 32, 2, 4, 2, 64), 10);
    let draft = Generator::with_cache(&attention, 64, DType::F32).unwrap();
    let spec = SpeculationConfig { max_draft: 3, lookup: Some(1), adaptive: false };
    let mut g = Generator::with_cache(&attention, 64, DType::F32).unwrap();
    assert!(g.batches_samples());
    g.set_speculator(Some(Speculator::new(spec, Some(crate::inference::Drafter::Model(draft))).unwrap())).unwrap();
    assert!(!g.batches_samples());
    // Greedy speculation reproduces plain decoding.
    let greedy = GenerationConfig { sampling: SamplingConfig { repetition_penalty: 1.3, ..SamplingConfig::greedy() }, ..cfg };
    let got = g.sample_n(&prompt, &greedy, 2).unwrap();
    assert_same(&got, |i| reference(&attention, 64, DType::F32, &prompt, &greedy, i), "speculative");
    assert!(got[0].stats.draft_tokens > 0);
}

#[test]
fn compaction_fills_gaps_with_the_last_rows() {
    let rows = |live: &[bool]| compaction(&live.iter().map(|&l| l.then_some(1)).collect::<Vec<_>>());
    assert_eq!(rows(&[true, false, true, true, false, true]), [0, 5, 2, 3]);
    assert_eq!(rows(&[false, false, true]), [2]);
    assert_eq!(rows(&[true, true, false]), [0, 1]);
}

#[test]
fn any_token_limit_samples_like_generate() {
    // `generate` takes any `max_new_tokens` (the context bounds it); so do the rows.
    let m = model(TransformerConfig::new(13, 32, 2, 4, 2, 64), 6);
    let cfg = GenerationConfig { max_new_tokens: usize::MAX, ..sampled(10, 3, 5) };
    let got = Generator::with_cache(&m, 32, DType::F32).unwrap().sample_n(&[1, 2, 3], &cfg, 2).unwrap();
    assert_same(&got, |i| reference(&m, 32, DType::F32, &[1, 2, 3], &cfg, i), "unbounded");
}

#[test]
fn rows_filling_the_context_match_generate() {
    let m = model(TransformerConfig::new(13, 32, 2, 4, 2, 64), 6);
    let cfg = GenerationConfig { eos_id: None, max_new_tokens: 1000, ..sampled(10, 3, 5) };
    let prompt = [1u32, 2, 3, 4, 5];
    let got = Generator::with_cache(&m, 16, DType::F16).unwrap().sample_n(&prompt, &cfg, 6).unwrap();
    assert!(got.iter().all(|g| g.stop == StopReason::ContextFull), "{:?}", got.iter().map(|g| g.stop).collect::<Vec<_>>());
    assert_same(&got, |i| reference(&m, 16, DType::F16, &prompt, &cfg, i), "context full");
}

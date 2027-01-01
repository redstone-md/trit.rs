//! Speculative decoding gives the output of plain decoding, guessing with
//! draft models, prediction heads and prompt lookup.

use std::sync::Arc;

use super::drafter::DraftLength;
use super::lookup::{lookup, LOOKUP_MAX_NGRAM};
use super::*;
use crate::data::Tokens;
use crate::dtype::DType;
use crate::inference::MtpDrafter;
use crate::inference::{GenerationConfig, JsonMachine, Schema, StopReason};
use crate::models::{LayerAttention, LinearAttentionConfig, Transformer, TransformerConfig};
use crate::nn::Module;
use crate::tokenizer::CharTokenizer;

const CONTEXT: usize = 96;

/// Every test model has a multi-token prediction head.
fn attention_config(vocab: usize) -> TransformerConfig {
    TransformerConfig { mtp_layers: 1, ..TransformerConfig::new(vocab, 16, 2, 2, 1, 128) }
}

/// Qwen3.5-like: Gated DeltaNet layers around a gated full-attention layer.
fn hybrid_config(vocab: usize) -> TransformerConfig {
    let mut c = TransformerConfig::new(vocab, 32, 3, 4, 2, 128);
    c.head_dim = 8;
    c.layer_types = vec![LayerAttention::Linear, LayerAttention::Full, LayerAttention::Linear];
    c.linear_attention = Some(LinearAttentionConfig {
        key_heads: 2,
        value_heads: 4,
        key_dim: 8,
        value_dim: 6,
        conv_kernel: 4,
        kind: Default::default(),
        gate_lower_bound: None,
        sigmoid_gate: false,
    });
    (c.attn_output_gate, c.qk_norm, c.mtp_layers) = (true, true, 1);
    c
}

fn model(cfg: TransformerConfig, seed: u64) -> Transformer {
    crate::rng::manual_seed(seed);
    Transformer::new(cfg).unwrap()
}

fn plain(m: &Transformer) -> Generator<'_> {
    Generator::with_cache(m, CONTEXT, DType::F32).unwrap()
}

/// Model guessing for a test generator over `target`.
#[derive(Clone, Copy)]
enum Guesser<'m> {
    Draft(&'m Transformer),
    /// The target's prediction head.
    Mtp,
}

impl<'m> Guesser<'m> {
    fn drafter(self, target: &'m Transformer, context: usize) -> Drafter<'m> {
        match self {
            Self::Draft(m) => Drafter::Model(Generator::with_cache(m, context, DType::F32).unwrap()),
            Self::Mtp => Drafter::Mtp(MtpDrafter::new(target, context, DType::F32).unwrap()),
        }
    }
}

/// Generator over `m` with a context of `context` guessing with `guesser` and/or prompt lookup.
fn speculative_with<'m>(m: &'m Transformer, context: usize, guesser: Option<Guesser<'m>>, spec: SpeculationConfig) -> Generator<'m> {
    let mut g = Generator::with_cache(m, context, DType::F32).unwrap();
    g.set_speculator(Some(Speculator::new(spec, guesser.map(|d| d.drafter(m, context))).unwrap())).unwrap();
    g
}

/// Generator over `m` guessing up to 4 tokens with `guesser` and/or prompt lookup.
fn speculative<'m>(m: &'m Transformer, guesser: Option<Guesser<'m>>, lookup: Option<usize>, adaptive: bool) -> Generator<'m> {
    speculative_with(m, CONTEXT, guesser, SpeculationConfig { max_draft: 4, lookup, adaptive })
}

#[test]
fn only_a_draft_model_lengthens_lookup_ngrams() {
    let (target, draft) = (model(attention_config(13), 1), model(attention_config(13), 2));
    let ngram = |g: Option<Guesser>| SpeculationConfig::default_lookup_ngram(g.map(|g| g.drafter(&target, CONTEXT)).as_ref());
    assert_eq!(ngram(Some(Guesser::Draft(&draft))), SpeculationConfig::DEFAULT_LOOKUP_NGRAM_WITH_DRAFT);
    assert_eq!(ngram(Some(Guesser::Mtp)), SpeculationConfig::DEFAULT_LOOKUP_NGRAM);
    assert_eq!(ngram(None), SpeculationConfig::DEFAULT_LOOKUP_NGRAM);
}

fn prompt(seed: u32, vocab: u32) -> Vec<u32> {
    // Repeated pieces give prompt lookup something to find.
    let piece: Vec<u32> = (0..3 + seed % 4).map(|i| (seed * 7 + i * 5) % vocab).collect();
    piece.iter().chain(&[seed % vocab]).chain(&piece).copied().collect()
}

fn greedy(max_new_tokens: usize) -> GenerationConfig {
    // The penalty depends on the history at every guessed position.
    let sampling = SamplingConfig { repetition_penalty: 1.3, ..SamplingConfig::greedy() };
    with_sampling(max_new_tokens, sampling)
}

fn with_sampling(max_new_tokens: usize, sampling: SamplingConfig) -> GenerationConfig {
    GenerationConfig { max_new_tokens, sampling, ..Default::default() }
}

#[test]
fn speculative_greedy_matches_plain_greedy_with_penalties_and_biases() {
    let (target, other) = (model(attention_config(13), 1), model(attention_config(13), 2));
    let sampling = SamplingConfig {
        presence_penalty: 0.4,
        frequency_penalty: 0.3,
        repetition_window: 12,
        logit_bias: vec![(2, 1.5), (5, -100.0), (7, -0.5)],
        ..SamplingConfig::greedy()
    };
    let cfg = with_sampling(24, sampling);
    for seed in 0..6 {
        let prompt = prompt(seed, 13);
        let want = plain(&target).generate(&prompt, &cfg, |_| true).unwrap();
        assert!(!want.tokens.contains(&5), "token 5 is banned");
        assert_ne!(want.tokens, plain(&target).generate(&prompt, &with_sampling(24, SamplingConfig::greedy()), |_| true).unwrap().tokens);
        for (guesser, lookup) in [(Guesser::Draft(&target), None), (Guesser::Draft(&other), Some(2)), (Guesser::Mtp, None)] {
            let got = speculative(&target, Some(guesser), lookup, false).generate(&prompt, &cfg, |_| true).unwrap();
            assert_eq!((got.tokens, got.stop), (want.tokens.clone(), want.stop), "prompt {seed}");
            if matches!(guesser, Guesser::Draft(d) if std::ptr::eq(d, &target)) {
                assert_eq!(got.stats.accepted_tokens, got.stats.draft_tokens, "the model rejected its own guesses");
            }
        }
    }
}

#[test]
fn speculative_greedy_matches_plain_greedy() {
    for (kind, cfg) in [("attention", attention_config as fn(usize) -> TransformerConfig), ("hybrid", hybrid_config)] {
        let target = model(cfg(13), 1);
        let other = model(cfg(13), 2);
        for seed in 0..6 {
            let (first, second) = (prompt(seed, 13), prompt(seed + 3, 13));
            let mut reference = plain(&target);
            let expected =
                [reference.generate(&first, &greedy(20), |_| true).unwrap(), reference.generate(&second, &greedy(12), |_| true).unwrap()];
            for (name, guesser, lookup) in [
                ("same draft", Some(Guesser::Draft(&target)), None),
                ("other draft", Some(Guesser::Draft(&other)), None),
                ("lookup", None, Some(1)),
                ("both", Some(Guesser::Draft(&other)), Some(2)),
                ("head", Some(Guesser::Mtp), None),
                ("head and lookup", Some(Guesser::Mtp), Some(2)),
            ] {
                for adaptive in [true, false] {
                    let mut g = speculative(&target, guesser, lookup, adaptive);
                    // A second turn continues the context (and the drafter's).
                    let got = [g.generate(&first, &greedy(20), |_| true).unwrap(), g.generate(&second, &greedy(12), |_| true).unwrap()];
                    for (got, want) in got.iter().zip(&expected) {
                        assert_eq!((&got.tokens, got.stop), (&want.tokens, want.stop), "{kind}, {name}, prompt {seed}");
                        assert!(got.stats.decode_passes <= want.stats.decode_passes);
                    }
                    assert_eq!(g.history(), reference.history(), "{kind}, {name}, prompt {seed}");
                    let stats = &got[0].stats;
                    // An untrained head is never confident.
                    let unsure = adaptive && name == "head";
                    assert!(unsure || stats.draft_tokens > 0, "{kind}, {name}: no guesses");
                    if name == "same draft" {
                        assert_eq!(stats.accepted_tokens, stats.draft_tokens, "{kind}: a model rejected its own guesses");
                        assert!(stats.decode_passes < got[0].tokens.len(), "{kind}: no pass saved");
                    }
                }
            }
        }
    }
}

#[test]
fn resumed_prompts_match_plain_generation() {
    let target = model(hybrid_config(13), 3);
    let draft = model(hybrid_config(13), 4);
    let cfg = GenerationConfig { checkpoint_before: Some(12), ..greedy(8) };
    for guesser in [Guesser::Draft(&draft), Guesser::Mtp] {
        let mut reference = plain(&target);
        let mut g = speculative(&target, Some(guesser), Some(2), true);
        // Server pattern: each request resends the conversation, partly
        // cached; the last one repeats the one before.
        let mut conversation = prompt(1, 12);
        conversation.push(12);
        for turn in 0..5 {
            let n = reference.resume_from(&conversation);
            let want = reference.generate(&conversation[n..], &cfg, |_| true).unwrap();
            let m = g.resume_from(&conversation);
            assert_eq!(m, n, "turn {turn}");
            let got = g.generate(&conversation[m..], &cfg, |_| true).unwrap();
            assert_eq!(got.tokens, want.tokens, "turn {turn}");
            if turn < 3 {
                conversation.extend(&want.tokens);
                conversation.extend([12, turn % 12, 12]);
            }
        }
    }
}

#[test]
fn stops_inside_accepted_runs_cut_like_plain_decoding() {
    let configs = [attention_config as fn(usize) -> TransformerConfig, hybrid_config];
    for (cfg, head) in configs.into_iter().flat_map(|c| [(c, false), (c, true)]) {
        let target = model(cfg(11), 5);
        // The target as its own draft model always guesses right.
        let guesser = if head { Guesser::Mtp } else { Guesser::Draft(&target) };
        let p = prompt(2, 11);
        let free = plain(&target).generate(&p, &greedy(16), |_| true).unwrap().tokens;
        let check = |cfg: &GenerationConfig, context: usize, stop_after: Option<usize>| {
            let run = |g: &mut Generator<'_>| {
                let mut seen = Vec::new();
                let out = g
                    .generate(&p, cfg, |t| {
                        seen.push(t);
                        stop_after.is_none_or(|n| seen.len() < n)
                    })
                    .unwrap();
                // Streamed tokens are the output in order, without a final stop token.
                assert_eq!(&seen[..], &out.tokens[..seen.len()]);
                // A full context refuses the next turn either way.
                let next = g.generate(&[3], &greedy(3), |_| true).map(|n| n.tokens).ok();
                (out.tokens, out.stop, g.history().to_vec(), next)
            };
            let mut reference = Generator::with_cache(&target, context, DType::F32).unwrap();
            let want = run(&mut reference);
            let spec = SpeculationConfig { max_draft: 6, lookup: Some(1), adaptive: false };
            let mut g = speculative_with(&target, context, Some(guesser), spec);
            assert_eq!(run(&mut g), want, "{cfg:?}, context {context}, stop after {stop_after:?}");
            want.1
        };
        let mut seen = Vec::new();
        for n in [1, 2, 3, 5, 8] {
            seen.push(check(&greedy(n), CONTEXT, None));
            seen.push(check(&GenerationConfig { eos_id: Some(free[n]), ..greedy(16) }, CONTEXT, None));
            seen.push(check(&GenerationConfig { stop_tokens: vec![free[n], free[n + 1]], ..greedy(16) }, CONTEXT, None));
            seen.push(check(&greedy(16), p.len() + n, None));
            seen.push(check(&greedy(16), CONTEXT, Some(n)));
        }
        let all = [StopReason::MaxTokens, StopReason::StopToken, StopReason::ContextFull, StopReason::Callback];
        assert!(all.iter().all(|r| seen.contains(r)), "{seen:?}");
    }
}

#[test]
fn constrained_speculation_matches_plain_constrained_decoding() {
    let tok = CharTokenizer::from_text("{}[]\":,. 0123456789abcdetrufnls");
    let schema = Arc::new(Schema::compile(&serde_json::json!({ "type": "object" })).unwrap());
    for cfg in [attention_config as fn(usize) -> TransformerConfig, hybrid_config] {
        let target = model(cfg(tok.vocab_size()), 7);
        let draft = model(cfg(tok.vocab_size()), 8);
        for seed in 0..4u32 {
            let p = tok.encode(&format!("{{\"a\": {seed}, \"b\": [1, 2]}} {{\"a\": "));
            let gen = GenerationConfig { eos_id: Some(0), ..greedy(30) };
            let run = |g: &mut Generator<'_>| {
                let mut machine = JsonMachine::new(schema.clone());
                let out = g.generate_text_guided(&tok, &p, &gen, &[], Some(&mut machine), |_| true).unwrap();
                (out.text, out.generation.tokens)
            };
            let want = run(&mut plain(&target));
            for (guesser, lookup) in [
                (Some(Guesser::Draft(&draft)), None),
                (None, Some(1)),
                (Some(Guesser::Draft(&target)), Some(3)),
                (Some(Guesser::Mtp), None),
            ] {
                let mut g = speculative(&target, guesser, lookup, true);
                assert_eq!(run(&mut g), want, "prompt {seed}");
            }
        }
    }
}

/// Empirical distribution of the second sampled token over `runs` seeds.
fn second_token_frequencies(
    make: impl Fn() -> Generator<'static>,
    prompt: &[u32],
    sampling: &SamplingConfig,
    runs: u64,
) -> (Vec<f64>, f64) {
    let mut counts = vec![0.0; 6];
    let mut accepted = 0;
    let mut drafted = 0;
    for seed in 0..runs {
        let cfg =
            GenerationConfig { max_new_tokens: 2, sampling: SamplingConfig { seed: Some(seed), ..sampling.clone() }, ..Default::default() };
        let out = make().generate(prompt, &cfg, |_| true).unwrap();
        counts[out.tokens[1] as usize] += 1.0 / runs as f64;
        (accepted, drafted) = (accepted + out.stats.accepted_tokens, drafted + out.stats.draft_tokens);
    }
    (counts, accepted as f64 / drafted.max(1) as f64)
}

#[test]
fn speculative_sampling_keeps_the_target_distribution() {
    let target: &'static Transformer = Box::leak(Box::new(model(attention_config(6), 9)));
    let draft: &'static Transformer = Box::leak(Box::new(model(attention_config(6), 10)));
    let prompt = [1u32, 4, 1];
    let sampling = SamplingConfig { temperature: 1.5, top_k: 5, repetition_penalty: 1.5, ..SamplingConfig::UNFILTERED };
    // Exact distribution of the second token: Σ p(t1) · p(t2 | t1).
    let sampler = Sampler::new(sampling.clone());
    let next = |seq: &[u32]| {
        let logits = crate::tensor::no_grad(|| target.forward(&Tokens::single(seq), None).to_vec());
        sampler.distribution(&logits[(seq.len() - 1) * 6..], seq)
    };
    let first = next(&prompt);
    let exact: Vec<f64> =
        (0..6).map(|t2| (0..6u32).map(|t1| first.prob(t1) as f64 * next(&[&prompt[..], &[t1]].concat()).prob(t2) as f64).sum()).collect();
    let runs = 3000;
    for (name, lookup, guesser) in
        [("draft model", None, Some(Guesser::Draft(draft))), ("lookup", Some(1), None), ("head", None, Some(Guesser::Mtp))]
    {
        let make = || speculative_with(target, 16, guesser, SpeculationConfig { max_draft: 1, lookup, adaptive: false });
        let (freq, acceptance) = second_token_frequencies(make, &prompt, &sampling, runs);
        let distance: f64 = freq.iter().zip(&exact).map(|(f, e)| (f - e).abs()).sum::<f64>() / 2.0;
        assert!(distance < 0.04, "{name}: total variation {distance}: {freq:?} vs {exact:?}");
        assert!(acceptance > 0.05 && acceptance < 0.95, "{name}: acceptance {acceptance}");
    }
}

#[test]
fn passes_of_up_to_a_chunk_of_guesses() {
    let mut cfg = attention_config(13);
    cfg.max_seq_len = 1024;
    let target = model(cfg, 11);
    let make = |max_draft| {
        let spec = SpeculationConfig { max_draft, lookup: None, adaptive: true };
        Speculator::new(spec, Some(Guesser::Draft(&target).drafter(&target, 1024)))
    };
    assert!(make(PREFILL_CHUNK).is_err());
    let p = prompt(1, 13);
    let want = Generator::with_cache(&target, 1024, DType::F32).unwrap().generate(&p, &greedy(300), |_| true).unwrap();
    let mut g = Generator::with_cache(&target, 1024, DType::F32).unwrap();
    g.set_speculator(Some(make(PREFILL_CHUNK - 1).unwrap())).unwrap();
    let got = g.generate(&p, &greedy(300), |_| true).unwrap();
    assert_eq!(got.tokens, want.tokens);
    // The first round guesses a whole chunk's worth.
    assert!(got.stats.decode_passes <= 3, "{:?}", got.stats);
}

#[test]
fn a_draft_with_a_shorter_context_guesses_while_the_context_fits() {
    for cfg in [attention_config as fn(usize) -> TransformerConfig, hybrid_config] {
        let target = model(cfg(13), 12);
        let mut short = cfg(13);
        short.max_seq_len = 32;
        let draft = model(short, 12);
        let p = prompt(2, 13);
        let want = plain(&target).generate(&p, &greedy(60), |_| true).unwrap();
        for lookup in [None, Some(2)] {
            let spec = SpeculationConfig { max_draft: 4, lookup, adaptive: true };
            let mut g = speculative_with(&target, CONTEXT, Some(Guesser::Draft(&draft)), spec);
            let got = g.generate(&p, &greedy(60), |_| true).unwrap();
            assert_eq!(got.tokens, want.tokens, "{lookup:?}");
            assert!(got.stats.draft_tokens > 0);
            // A later turn starts past the draft's context.
            let next = g.generate(&[3, 4], &greedy(4), |_| true).unwrap();
            assert_eq!(next.tokens.len(), 4);
        }
    }
}

#[test]
fn lookup_continues_the_latest_longest_match() {
    let ctx = [1, 2, 3, 9, 1, 2, 3, 7, 5, 4, 2, 3];
    // `2 3` occurs twice before the end; the latest is followed by `7 5 4`.
    assert_eq!(lookup(&ctx, 2, 3), &[7, 5, 4]);
    assert_eq!(lookup(&ctx, 2, 10), &[7, 5, 4, 2, 3]);
    // `4 2 3` (longer) has no earlier occurrence; a single token does.
    assert_eq!(lookup(&[5, 6, 5], 1, 4), &[6, 5]);
    assert_eq!(lookup(&[5, 6, 5], 2, 4), &[] as &[u32]);
    assert_eq!(lookup(&[5], 1, 4), &[] as &[u32]);
    // The longer n-gram wins over a later shorter match.
    assert_eq!(lookup(&[1, 2, 8, 3, 2, 9, 1, 2], 1, 1), &[8]);
    // N-grams longer than LOOKUP_MAX_NGRAM can be asked for.
    let piece: Vec<u32> = (10..30).collect();
    let ctx: Vec<u32> = [&piece[..], &[1], &piece[..12]].concat();
    assert_eq!(lookup(&ctx, LOOKUP_MAX_NGRAM, 4), &[22, 23, 24, 25]);
    assert_eq!(lookup(&ctx, 12, 4), &[22, 23, 24, 25]);
    assert_eq!(lookup(&ctx, 13, 4), &[] as &[u32]);
}

#[test]
fn draft_length_follows_acceptance() {
    let mut len = DraftLength::new(6);
    len.update(6, 2);
    assert_eq!(len.current, 3);
    len.update(3, 3);
    assert_eq!(len.current, 4);
    len.update(4, 0);
    assert_eq!(len.current, 1);
    (0..10).for_each(|_| len.update(len.current, len.current));
    assert_eq!(len.current, 6);
}

#[test]
fn the_most_likely_token_has_the_probability_of_a_softmax() {
    let logits: Vec<f32> = crate::testing::randn_vec(1000, 4).iter().map(|x| 4.0 * x).collect();
    let mut probabilities = logits.clone();
    crate::kernels::softmax::softmax_inplace(&mut probabilities);
    assert!((top_probability(&logits) - probabilities.iter().copied().fold(0.0, f32::max)).abs() < 1e-4);
    assert_eq!(top_probability(&[f32::NEG_INFINITY, 3.0, f32::NEG_INFINITY]), 1.0);
}

/// Without training the head is unsure of every token; with much larger
/// logits it is sure of all, and guesses as many as it may.
#[test]
fn guesses_of_the_head_are_checked_if_it_is_sure() {
    for (sure, per_pass) in [(false, 0), (true, 4)] {
        let target = model(TransformerConfig { tie_embeddings: false, ..attention_config(11) }, 5);
        if sure {
            let params = target.named_params();
            let head = params.iter().find(|p| p.name == "lm_head.weight").unwrap();
            head.tensor.data_mut().iter_mut().for_each(|w| *w *= 1e4);
        }
        let want = plain(&target).generate(&prompt(2, 11), &greedy(40), |_| true).unwrap();
        let got = speculative(&target, Some(Guesser::Mtp), None, true).generate(&prompt(2, 11), &greedy(40), |_| true).unwrap();
        assert_eq!(got.tokens, want.tokens);
        let (guesses, passes) = (got.stats.draft_tokens, got.stats.decode_passes);
        // The last passes have fewer tokens left to guess.
        let last: usize = (1..=per_pass).sum();
        assert!(guesses <= per_pass * passes && guesses + last >= per_pass * passes, "{sure}: {guesses} in {passes} passes");
    }
}

#[test]
fn vocabularies_must_match() {
    let a = CharTokenizer::from_text("abc");
    let b = CharTokenizer::from_text("abd");
    assert!(check_same_vocabulary(&a, &a).is_ok());
    assert!(check_same_vocabulary(&a, &b).is_err());
    // Tokens past the end of either tokenizer are not compared.
    let short = CharTokenizer::from_text("ab");
    assert!(check_same_vocabulary(&a, &short).is_ok());
    assert!(check_same_vocabulary(&short, &a).is_ok());
}

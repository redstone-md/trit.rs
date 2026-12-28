//! Sampler tests: filters, penalties, constraints and settings.

use super::*;

#[test]
fn greedy_and_penalty() {
    let mut s = Sampler::new(SamplingConfig::greedy());
    assert_eq!(s.sample(&[0.1, 3.0, 2.9], &[]), 1);
    let mut s = Sampler::new(SamplingConfig { repetition_penalty: 2.0, ..SamplingConfig::greedy() });
    assert_eq!(s.sample(&[0.1, 3.0, 2.9], &[1]), 2);
}

#[test]
fn penalty_applies_once_per_distinct_token() {
    let mut s = Sampler::new(SamplingConfig { repetition_penalty: 2.0, repetition_window: 4, ..SamplingConfig::greedy() });
    // 2.0 / 2 = 1.0 > 0.9 however often token 0 was seen (not 2.0 / 2 / 2 = 0.5).
    assert_eq!(s.sample(&[2.0, 0.9], &[0, 0]), 0);
    assert_eq!(s.sample(&[2.0, 0.9], &[0; 6]), 0);
    // Negative logits are multiplied once: -0.5 · 2 = -1.0 > -1.1.
    assert_eq!(s.sample(&[-0.5, -1.1], &[0, 0, 0]), 0);
    // Only the window counts: token 0 last seen 5 tokens ago is not penalised.
    assert_eq!(s.sample(&[2.0, 1.5, 0.0], &[0, 2, 2, 2, 2]), 0);
    assert_eq!(s.sample(&[2.0, 1.5, 0.0], &[2, 2, 2, 0, 2]), 1);
    let d = Sampler::new(SamplingConfig { repetition_penalty: 1.1, ..SamplingConfig::UNFILTERED }).distribution(&[3.0, 1.0], &[0; 10]);
    let expected = 1.0 / (1.0 + (1.0f32 - 3.0 / 1.1).exp());
    assert!((d.prob(0) - expected).abs() < 1e-5, "{} vs {expected}", d.prob(0));
}

#[test]
fn presence_and_frequency_penalties_count_the_window() {
    let logits = [3.0, 2.0, -1.0];
    let with = |presence_penalty, frequency_penalty, repetition_penalty, repetition_window| {
        let penalties =
            SamplingConfig { presence_penalty, frequency_penalty, repetition_penalty, repetition_window, ..SamplingConfig::DEFAULT };
        Sampler::new(penalties).penalized(&logits, &[2, 0, 0, 1, 0, 9])
    };
    assert_eq!(with(0.5, 0.0, 1.0, 64), [2.5, 1.5, -1.5]);
    assert_eq!(with(0.0, 0.5, 1.0, 64), [1.5, 1.5, -1.5]);
    assert_eq!(with(-1.0, 0.25, 1.0, 64), [3.25, 2.75, -0.25]);
    // Only the last 4 tokens: 0 twice, 1 once.
    assert_eq!(with(1.0, 0.5, 1.0, 4), [1.0, 0.5, -1.0]);
    // After the repetition penalty, as in llama.cpp.
    assert_eq!(with(0.5, 0.5, 2.0, 64), [3.0 / 2.0 - 2.0, 0.0, -3.0]);
    assert_eq!(with(2.0, 2.0, 1.0, 0), logits);
    let mut s = Sampler::new(SamplingConfig { frequency_penalty: 0.6, ..SamplingConfig::greedy() });
    assert_eq!((s.sample(&logits, &[0]), s.sample(&logits, &[0, 0])), (0, 1));
}

#[test]
fn logit_biases_shift_and_ban_tokens() {
    let logits = [3.0, 2.0, 1.0, 0.0];
    let biased = |logit_bias: &[(u32, f32)], cfg: SamplingConfig| Sampler::new(SamplingConfig { logit_bias: logit_bias.to_vec(), ..cfg });
    // Ids outside the vocabulary are ignored.
    let mut s = biased(&[(2, 5.0), (0, -1.0), (4, 100.0), (u32::MAX, -100.0)], SamplingConfig::greedy());
    assert_eq!(s.penalized(&logits, &[]), [2.0, 2.0, 6.0, 0.0]);
    assert_eq!(s.sample(&logits, &[]), 2);
    // A ban holds for every way to sample, even against an infinite-looking lead.
    let lead = [1e30, 2.0, 1.0, 0.0];
    for cfg in [SamplingConfig::greedy(), SamplingConfig { seed: Some(1), ..SamplingConfig::UNFILTERED }] {
        let mut s = biased(&[(0, -100.0), (1, -100.0)], cfg);
        assert_eq!(s.distribution(&lead, &[]).prob(0), 0.0);
        for _ in 0..200 {
            assert!(s.sample(&lead, &[]) > 1);
            assert!(s.sample_where(&lead, &[], |_| true).unwrap() > 1);
            assert_eq!(s.sample_where(&lead, &[], |t| t < 2), None, "nothing else is acceptable");
            assert!(s.verify(&lead, &[], 0, &Distribution::one_hot(0)) > 1);
        }
    }
    // The largest bias does not override a constraint.
    let mut s = biased(&[(3, 100.0)], SamplingConfig::greedy());
    assert_eq!((s.sample(&logits, &[]), s.sample_where(&logits, &[], |t| t != 3)), (3, Some(0)));
    // With every token banned there is nothing to choose by, but a token to return.
    let mut s = biased(&[(0, -100.0), (1, -100.0)], SamplingConfig { seed: Some(1), ..SamplingConfig::DEFAULT });
    assert!(s.sample(&[1.0, 2.0], &[]) < 2);
    assert_eq!(s.sample_where(&[1.0, 2.0], &[], |_| true), None);
}

#[test]
fn top_k_one_is_deterministic() {
    let mut s = Sampler::new(SamplingConfig { top_k: 1, seed: Some(3), ..SamplingConfig::UNFILTERED });
    for _ in 0..20 {
        assert_eq!(s.sample(&[0.0, 1.0, 5.0, 2.0], &[]), 2);
    }
}

#[test]
fn sampling_follows_distribution() {
    let mut s = Sampler::new(SamplingConfig { seed: Some(1), ..SamplingConfig::UNFILTERED });
    let logits = [0.0, (3.0f32).ln()];
    let ones = (0..4000).filter(|_| s.sample(&logits, &[]) == 1).count();
    assert!((ones as f32 / 4000.0 - 0.75).abs() < 0.03);
}

#[test]
fn speculative_verification_keeps_the_distribution() {
    let (target, draft) = ([1.0, 0.2, -0.5, 2.0, 0.0, 0.7], [0.0, 1.5, 0.3, -1.0, 0.8, 0.7]);
    let mut s = Sampler::new(SamplingConfig { temperature: 0.8, top_k: 4, seed: Some(5), ..SamplingConfig::UNFILTERED });
    let mut drafter = Sampler::new(SamplingConfig { seed: Some(6), ..SamplingConfig::UNFILTERED });
    let p = s.distribution(&target, &[]);
    let runs = 40_000;
    let mut counts = [0usize; 6];
    for _ in 0..runs {
        let (x, q) = drafter.sample_draft(&draft, &[]);
        counts[s.verify(&target, &[], x, &q) as usize] += 1;
    }
    for (t, &c) in counts.iter().enumerate() {
        assert!((c as f32 / runs as f32 - p.prob(t as u32)).abs() < 0.01, "token {t}: {counts:?}");
    }
    // Greedy verification gives the greedy token, whatever the guess.
    let mut greedy = Sampler::new(SamplingConfig::greedy());
    for x in 0..6 {
        assert_eq!(greedy.verify(&target, &[], x, &Distribution::one_hot(x)), 3);
    }
}

#[test]
fn json_overrides_ignore_unset_values() {
    let d = SamplingConfig::DEFAULT;
    let unset = serde_json::json!({ "seed": -1, "top_k": -1, "repeat_last_n": -1, "temperature": null, "foo": "x" });
    assert_eq!(d.with_overrides(&unset).unwrap(), d);
    let c = d.with_overrides(&serde_json::json!({ "repetition_penalty": 1.2, "repeat_penalty": 1.5, "seed": 7, "temperature": 0.1 }));
    let c = c.unwrap();
    assert_eq!((c.repetition_penalty, c.seed, c.temperature, c.top_k), (1.5, Some(7), 0.1, d.top_k));
    let c = d.with_overrides(&serde_json::json!({ "top_k": 5.0, "repeat_last_n": 0, "seed": 1e3 })).unwrap();
    assert_eq!((c.top_k, c.repetition_window, c.seed), (5, 0, Some(1000)));
    let c =
        d.with_overrides(&serde_json::json!({ "presence_penalty": -2, "frequency_penalty": 0.5, "logit_bias": { "7": -100, "3": 1.5 } }));
    let mut c = c.unwrap();
    c.logit_bias.sort_unstable_by_key(|b| b.0);
    assert_eq!((c.presence_penalty, c.frequency_penalty, &c.logit_bias), (-2.0, 0.5, &vec![(3, 1.5), (7, -100.0)]));
    // llama.cpp's pairs; an empty list clears the defaults, null keeps them.
    let pairs = c.with_overrides(&serde_json::json!({ "logit_bias": [[5, 2], [6, false]] })).unwrap();
    assert_eq!(pairs.logit_bias, [(5, 2.0), (6, -100.0)]);
    assert_eq!(c.with_overrides(&serde_json::json!({ "logit_bias": null })).unwrap(), c);
    assert!(c.with_overrides(&serde_json::json!({ "logit_bias": [] })).unwrap().logit_bias.is_empty());
    // Neither spelling may grow without bound (duplicates count).
    let (most, more) = (vec![(1, 0); MAX_BIASES], vec![(1, 0); MAX_BIASES + 1]);
    assert_eq!(d.with_overrides(&serde_json::json!({ "logit_bias": most })).unwrap().logit_bias.len(), MAX_BIASES);
    let object: serde_json::Map<_, _> = (0..=MAX_BIASES).map(|i| (i.to_string(), 0.into())).collect();
    for bias in [serde_json::json!(more), object.into()] {
        let e = d.with_overrides(&serde_json::json!({ "logit_bias": bias })).unwrap_err().to_string();
        assert!(e.ends_with("'logit_bias' must have at most 4096 entries, not 4097"), "{e}");
    }
    // Settings saved before these fields existed still load.
    let mut old = serde_json::to_value(&d).unwrap();
    for key in ["presence_penalty", "frequency_penalty", "logit_bias"] {
        old.as_object_mut().unwrap().remove(key).unwrap();
    }
    assert_eq!(serde_json::from_value::<SamplingConfig>(old).unwrap(), d);
}

#[test]
fn json_overrides_reject_wrong_types_and_ranges() {
    for bad in [
        serde_json::json!({ "temperature": "0" }),
        serde_json::json!({ "top_p": "x" }),
        serde_json::json!({ "top_k": 2.5 }),
        serde_json::json!({ "top_k": -2 }),
        serde_json::json!({ "seed": "7" }),
        serde_json::json!({ "repeat_last_n": true }),
        serde_json::json!({ "temperature": -0.5 }),
        serde_json::json!({ "temperature": 1e39 }),
        serde_json::json!({ "top_p": -1 }),
        serde_json::json!({ "min_p": 7 }),
        serde_json::json!({ "repeat_penalty": 0 }),
        serde_json::json!({ "repetition_penalty": -1 }),
        serde_json::json!({ "presence_penalty": "bad" }),
        serde_json::json!({ "presence_penalty": 2.5 }),
        serde_json::json!({ "frequency_penalty": -2.1 }),
        serde_json::json!({ "logit_bias": 5 }),
        serde_json::json!({ "logit_bias": { "Hello": 5 } }),
        serde_json::json!({ "logit_bias": { "3": "x" } }),
        serde_json::json!({ "logit_bias": { "3": 101 } }),
        serde_json::json!({ "logit_bias": { "-3": 1 } }),
        serde_json::json!({ "logit_bias": [3, 1] }),
        serde_json::json!({ "logit_bias": [["Hello", 1]] }),
        serde_json::json!({ "logit_bias": [[3, true]] }),
    ] {
        // The message names the key and the value as sent.
        let e = SamplingConfig::DEFAULT.with_overrides(&bad).unwrap_err().to_string();
        let (key, value) = bad.as_object().unwrap().iter().next().unwrap();
        assert!(e.contains(&format!("'{key}'")) && e.ends_with(&format!("not {value}")), "{bad}: {e}");
    }
    // Every spelling sent must be valid, not only the one that counts.
    let e = SamplingConfig::DEFAULT.with_overrides(&serde_json::json!({ "repeat_penalty": 1.5, "repetition_penalty": "x" }));
    assert!(e.unwrap_err().to_string().contains("'repetition_penalty'"));
    assert!(SamplingConfig::DEFAULT.validate().is_ok() && SamplingConfig::greedy().validate().is_ok());
}

#[test]
fn tiny_temperatures_sample_greedily() {
    // Dividing these logits by 1e-38 overflows; the pick must still be the most likely token.
    let logits = [3.0, 40.0, 39.5, -2.0];
    for temperature in [1e-38, 1e-40, 1e-7] {
        let mut s = Sampler::new(SamplingConfig { temperature, seed: Some(1), ..SamplingConfig::UNFILTERED });
        assert!(s.config().is_greedy());
        for _ in 0..10 {
            assert_eq!(s.sample(&logits, &[]), 1, "{temperature}");
        }
        assert_eq!(s.sample_where(&logits, &[], |t| t != 1), Some(2));
        assert_eq!(s.distribution(&logits, &[]).prob(1), 1.0);
    }
    assert!(!SamplingConfig { temperature: 1e-3, ..SamplingConfig::UNFILTERED }.is_greedy());
}

#[test]
fn constrained_sampling() {
    let logits = [5.0, 4.0, 3.0, 2.0, 1.0];
    let mut greedy = Sampler::new(SamplingConfig::greedy());
    assert_eq!(greedy.sample_where(&logits, &[], |t| t >= 2), Some(2));
    assert_eq!(greedy.sample_where(&logits, &[], |t| t == 4), Some(4));
    assert_eq!(greedy.sample_where(&logits, &[], |_| false), None);
    let mut s = Sampler::new(SamplingConfig { seed: Some(4), ..SamplingConfig::UNFILTERED });
    for _ in 0..50 {
        assert!([1, 3].contains(&s.sample_where(&logits, &[], |t| t % 2 == 1).unwrap()));
    }
    // Only the vocabulary beyond the scanned head is acceptable.
    let big: Vec<f32> = (0..SCAN_LIMIT + 10).map(|i| -(i as f32)).collect();
    let mut calls = 0;
    let last = (SCAN_LIMIT + 9) as u32;
    assert_eq!(
        greedy.sample_where(&big, &[], |t| {
            calls += 1;
            t == last
        }),
        Some(last)
    );
    assert_eq!(calls, SAMPLE_TRIES + SCAN_LIMIT + 10 - SAMPLE_TRIES);
}

#[test]
fn top_p_truncates_tail() {
    let mut s = Sampler::new(SamplingConfig { top_p: 0.5, seed: Some(2), ..SamplingConfig::UNFILTERED });
    for _ in 0..50 {
        assert_eq!(s.sample(&[5.0, 0.0, 0.0], &[]), 0);
    }
}

/// The tokens and probabilities [`Sampler::filtered`] should keep with
/// `top_k` 0, by sorting the whole vocabulary, in double precision; `None`
/// when a cut is too close to a token's probability to call.
fn full_sort(logits: &[f32], c: &SamplingConfig) -> Option<Vec<(u32, f64)>> {
    let mut all: Vec<(u32, f64)> = logits.iter().enumerate().map(|(i, &l)| (i as u32, f64::from(l / c.temperature))).collect();
    all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let max = all[0].1;
    all.iter_mut().for_each(|(_, p)| *p = (*p - max).exp());
    let sum: f64 = all.iter().map(|(_, p)| p).sum();
    all.iter_mut().for_each(|(_, p)| *p /= sum);
    let (min_p, top_p) = (f64::from(c.min_p) * all[0].1, f64::from(c.top_p));
    if c.min_p < 1.0 && all.iter().any(|(_, p)| (p / min_p - 1.0).abs() < 1e-4) {
        return None;
    }
    all.retain(|(_, p)| *p >= min_p);
    let mut acc = 0.0;
    let ends: Vec<f64> = all.iter().map(|(_, p)| (acc += p, acc).1).collect();
    if top_p < 1.0 {
        if ends.iter().any(|end| (end - top_p).abs() < 1e-4) {
            return None;
        }
        all.truncate(ends.iter().position(|&end| end >= top_p).map_or(all.len(), |i| i + 1));
    }
    let kept: f64 = all.iter().map(|(_, p)| p).sum();
    Some(all.into_iter().map(|(t, p)| (t, p / kept)).collect())
}

#[test]
fn min_p_without_sorting_every_token_keeps_what_a_full_sort_keeps() {
    let mut rng = StdRng::seed_from_u64(11);
    let mut compared = 0;
    for case in 0..600 {
        let n = [3, 50, 3000][case % 3];
        let spread = [0.5, 4.0, 30.0][rng.gen_range(0..3)];
        let mut logits: Vec<f32> = (0..n).map(|_| spread * rng.gen_range(-1.0f32..1.0) + 7.0).collect();
        if case % 4 == 0 {
            // Many ties, as with logits of low precision.
            logits.iter_mut().for_each(|l| *l = (*l * 2.0).round() / 2.0);
        }
        let c = SamplingConfig {
            temperature: [0.05, 0.7, 1.0, 3.0][rng.gen_range(0..4)],
            min_p: [0.001, 0.05, 0.3, 1.0][rng.gen_range(0..4)],
            top_p: [0.3, 0.95, 1.0][rng.gen_range(0..3)],
            ..SamplingConfig::UNFILTERED
        };
        let Some(want) = full_sort(&logits, &c) else { continue };
        let got = Sampler::new(c.clone()).distribution(&logits, &[]);
        assert_eq!(got.tokens, want.iter().map(|w| w.0).collect::<Vec<_>>(), "{c:?}");
        for &(t, p) in &want {
            assert!((f64::from(got.prob(t)) - p).abs() < 1e-5, "{c:?}: {} vs {p}", got.prob(t));
        }
        compared += 1;
    }
    assert!(compared > 400, "only {compared} cases compared");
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
        SamplingConfig { presence_penalty: 2.1, ..d.clone() },
        SamplingConfig { frequency_penalty: f32::NAN, ..d.clone() },
        SamplingConfig { logit_bias: vec![(0, 1.0), (1, -100.5)], ..d.clone() },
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

#[test]
fn samples_derive_distinct_seeds() {
    let c = SamplingConfig { seed: Some(7), ..SamplingConfig::DEFAULT };
    assert_eq!(c.for_sample(0), c);
    let seeds: Vec<u64> = (0..4).flat_map(|s| (0..4).map(move |i| derive_seed(s, i))).collect();
    assert!(seeds.iter().enumerate().all(|(i, s)| !seeds[..i].contains(s)), "{seeds:?}");
    // Pinned: recorded samples depend on these seeds.
    assert_eq!(derive_seed(42, 3), 5_139_283_748_462_763_858);
    assert_eq!(SamplingConfig::DEFAULT.for_sample(3).seed, None);
}

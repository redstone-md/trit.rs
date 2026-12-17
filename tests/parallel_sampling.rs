//! Samples decoded together as the rows of one batch
//! ([`Generator::sample_n`]) draw exactly the tokens of batch-1 generation
//! with each sample's seed, for packed ternary models (the int8 tile
//! kernels) and for the architectures whose caches have more than keys and
//! values: MLA with the DSA indexer, Gemma 4 KV sharing with per-layer
//! inputs, and mixtures of experts.

use trit::dtype::DType;
use trit::inference::{Generation, StopReason};
use trit::io::{HfModel, SourceBuilder};
use trit::nn::ProjectionKind;
use trit::prelude::*;

const CONTEXT: usize = 48;

fn fixture(name: &str) -> Transformer {
    let hf = HfModel::open(format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).expect("fixture opens");
    let mut cfg = hf.config().clone();
    cfg.projection = ProjectionKind::Dense;
    cfg.quantize_activations = false;
    Transformer::build(cfg, &mut SourceBuilder::new(&hf)).expect("fixture builds")
}

/// A random model packed for inference: 2-bit ternary weights and int8
/// activations scaled per 128 inputs (as Bonsai).
fn packed() -> Transformer {
    manual_seed(17);
    let mut cfg = TransformerConfig::new(61, 256, 2, 4, 2, 128);
    cfg.activation_blocks = true;
    let dir = trit::testing::TempDir::new("parallel-sampling");
    let path = dir.file("model.trit");
    export_trit(&path, &Transformer::new(cfg).unwrap(), None, &ExportOptions::default()).unwrap();
    load_model(&path, &LoadOptions::default()).unwrap().model
}

fn config(eos: Option<u32>) -> GenerationConfig {
    let sampling = SamplingConfig { temperature: 1.3, top_k: 0, top_p: 0.98, min_p: 0.0, seed: Some(29), ..SamplingConfig::DEFAULT };
    GenerationConfig { max_new_tokens: 16, sampling, eos_id: eos, logprobs: Some(2), ..Default::default() }
}

fn check(name: &str, model: &Transformer, n: usize, threads: usize, eos: Option<u32>) -> Vec<Generation> {
    let vocab = model.config().vocab_size as u32;
    let prompt: Vec<u32> = (0..9).map(|i| (i * 7 + 3) % vocab).collect();
    let cfg = config(eos);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    let got = pool.install(|| Generator::with_cache(model, CONTEXT, DType::F32).unwrap().sample_n(&prompt, &cfg, n).unwrap());
    for (i, got) in got.iter().enumerate() {
        let cfg = GenerationConfig { sampling: cfg.sampling.for_sample(i), ..cfg.clone() };
        let want = pool.install(|| Generator::with_cache(model, CONTEXT, DType::F32).unwrap().generate(&prompt, &cfg, |_| true).unwrap());
        assert_eq!((&got.tokens, got.stop), (&want.tokens, want.stop), "{name}, {threads} threads, sample {i}");
        assert_eq!(got.logprobs, want.logprobs, "{name}, {threads} threads, sample {i}");
    }
    got
}

/// A token that some of `samples` drew and others did not: as the end of
/// sequence, it ends some rows early while the others go on. The tokens
/// drawn depend on how the platform rounds, so it is picked from them.
fn ending_some(samples: &[Generation]) -> u32 {
    let drawn_by_all = |t: u32| samples.iter().all(|g| g.tokens.contains(&t));
    samples.iter().flat_map(|g| g.tokens.iter().copied()).find(|&t| !drawn_by_all(t)).expect("samples that differ")
}

#[test]
fn packed_ternary_rows_match_batch_one_decoding() {
    let model = packed();
    for threads in [1, 4] {
        let eos = ending_some(&check("packed", &model, 9, threads, None));
        let got = check("packed", &model, 9, threads, Some(eos));
        let ended = got.iter().filter(|g| g.stop == StopReason::StopToken).count();
        assert!(ended > 0 && ended < got.len(), "some rows end early, others go on: {ended} of {}", got.len());
    }
}

#[test]
fn rows_of_other_architectures_match_batch_one_decoding() {
    for name in ["mla_dsa_tiny", "gemma4tiny_kvshare", "glm4moe_tiny"] {
        let model = fixture(name);
        for threads in [1, 4] {
            check(name, &model, 5, threads, Some(model.config().vocab_size as u32 / 2));
        }
    }
}

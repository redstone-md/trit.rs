//! Samples decoded together as the rows of one batch
//! ([`Generator::sample_n`]) draw exactly the tokens of batch-1 generation
//! with each sample's seed, at 1 and 4 threads and with every type of KV
//! cache: for packed ternary models (the int8 tile kernels), alone, with an
//! adapter file (16-bit low-rank factors) and with an 8-bit output head, and
//! for the architectures whose caches have more than keys and values: MLA
//! with the DSA indexer, Gemma 4 KV sharing with per-layer inputs, and
//! mixtures of experts. And the replies `trit improve` decodes together are
//! those it decodes one by one.

mod common;

use std::path::PathBuf;

use common::adapters::{adapter_file, load};
use common::models::qwen_like_tokenizer;
use trit::dtype::DType;
use trit::improve::{families::Arith, RolloutConfig, RolloutSampler, TaskRollouts, TaskSpec};
use trit::inference::{ChatTemplate, Generation, StopReason, Thinking};
use trit::io::{HfModel, SourceBuilder};
use trit::nn::ProjectionKind;
use trit::prelude::*;
use trit::testing::TempDir;

const CONTEXT: usize = 48;
/// Rows of a batch: more than a tile of six rows of the dense kernels.
const ROWS: usize = 9;
const THREADS: [usize; 2] = [1, 4];

fn fixture(name: &str) -> Transformer {
    let hf = HfModel::open(format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).expect("fixture opens");
    let mut cfg = hf.config().clone();
    cfg.projection = ProjectionKind::Dense;
    cfg.quantize_activations = false;
    Transformer::build(cfg, &mut SourceBuilder::new(&hf)).expect("fixture builds")
}

/// A random model of `vocab` tokens packed for inference in `dir`: 2-bit
/// ternary weights and int8 activations scaled per 128 inputs (as Bonsai),
/// its embeddings and output head stored as `head` (`None`: as other dense
/// tensors, `f16`).
fn packed_file(dir: &TempDir, vocab: usize, head: Option<DType>) -> PathBuf {
    manual_seed(17);
    let mut cfg = TransformerConfig::new(vocab, 256, 2, 4, 2, 512);
    cfg.activation_blocks = true;
    let path = dir.file("model.trit");
    export_trit(&path, &Transformer::new(cfg).unwrap(), None, &ExportOptions { head_dtype: head, ..Default::default() }).unwrap();
    path
}

fn config(eos: Option<u32>) -> GenerationConfig {
    let sampling = SamplingConfig { temperature: 1.3, top_k: 0, top_p: 0.98, min_p: 0.0, seed: Some(29), ..SamplingConfig::DEFAULT };
    GenerationConfig { max_new_tokens: 16, sampling, eos_id: eos, logprobs: Some(2), ..Default::default() }
}

/// `n` samples of `model` decoded together on `threads` threads with a
/// `cache` of keys and values, each checked against batch-1 generation.
fn check(name: &str, model: &Transformer, n: usize, threads: usize, cache: DType, eos: Option<u32>) -> Vec<Generation> {
    let vocab = model.config().vocab_size as u32;
    let prompt: Vec<u32> = (0..9).map(|i| (i * 7 + 3) % vocab).collect();
    let cfg = config(eos);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    let got = pool.install(|| Generator::with_cache(model, CONTEXT, cache).unwrap().sample_n(&prompt, &cfg, n).unwrap());
    let what = format!("{name}, {threads} threads, {cache} cache");
    for (i, got) in got.iter().enumerate() {
        let cfg = GenerationConfig { sampling: cfg.sampling.for_sample(i), ..cfg.clone() };
        let want = pool.install(|| Generator::with_cache(model, CONTEXT, cache).unwrap().generate(&prompt, &cfg, |_| true).unwrap());
        assert_eq!((&got.tokens, got.stop), (&want.tokens, want.stop), "{what}, sample {i}");
        assert_eq!(got.logprobs, want.logprobs, "{what}, sample {i}");
    }
    got
}

/// [`check`] with an end of sequence that ends some rows early while the
/// others go on, so that the batch shrinks and its rows move.
fn check_ragged(name: &str, model: &Transformer, threads: usize, cache: DType) {
    let eos = ending_some(&check(name, model, ROWS, threads, cache, None));
    let got = check(name, model, ROWS, threads, cache, Some(eos));
    let ended = got.iter().filter(|g| g.stop == StopReason::StopToken).count();
    assert!(ended > 0 && ended < got.len(), "{name}: some rows end early, others go on: {ended} of {}", got.len());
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
    let dir = TempDir::new("parallel-sampling-packed");
    let model = load(&packed_file(&dir, 61, None), None).unwrap();
    for threads in THREADS {
        for cache in [DType::F32, DType::F16, DType::BF16] {
            check_ragged("packed", &model, threads, cache);
        }
    }
}

#[test]
fn rows_of_a_packed_model_with_an_adapter_file_match_batch_one_decoding() {
    let dir = TempDir::new("parallel-sampling-adapter");
    let base = packed_file(&dir, 61, None);
    // Frozen 16-bit factors through the fused low-rank kernel, as a round's incumbent is loaded.
    let adapter = adapter_file(&dir, &base, 0.05, DType::F16);
    let model = load(&base, Some(&adapter)).unwrap();
    let tokens = |samples: Vec<Generation>| samples.into_iter().map(|g| g.tokens).collect::<Vec<_>>();
    let plain = check("base", &load(&base, None).unwrap(), ROWS, 1, DType::F32, None);
    assert_ne!(tokens(check("adapted", &model, ROWS, 1, DType::F32, None)), tokens(plain), "the adapter changes the samples");
    for threads in THREADS {
        for cache in [DType::F32, DType::F16] {
            check_ragged("adapted", &model, threads, cache);
        }
    }
}

#[test]
fn rows_of_a_packed_model_with_a_q8_head_match_batch_one_decoding() {
    let dir = TempDir::new("parallel-sampling-q8-head");
    let model = load(&packed_file(&dir, 61, Some(DType::Q8)), None).unwrap();
    for threads in THREADS {
        check_ragged("q8 head", &model, threads, DType::F32);
    }
}

#[test]
fn rows_of_other_architectures_match_batch_one_decoding() {
    for name in ["mla_dsa_tiny", "gemma4tiny_kvshare", "glm4moe_tiny"] {
        let model = fixture(name);
        for threads in THREADS {
            check(name, &model, ROWS, threads, DType::F32, Some(model.config().vocab_size as u32 / 2));
        }
    }
}

#[test]
fn rows_of_an_adapted_bonsai_like_model_are_the_replies_decoded_one_by_one() {
    let dir = TempDir::new("parallel-sampling-rollouts");
    let tok = qwen_like_tokenizer();
    let base = packed_file(&dir, tok.vocab_size(), None);
    let model = load(&base, Some(&adapter_file(&dir, &base, 0.05, DType::F16))).unwrap();
    let tasks = TaskSpec::parse("arith:2x1+3x2").unwrap().tasks(3, 1);
    // Nearly flat on a random model, so that replies differ and end apart.
    let sampling = SamplingConfig { temperature: 1.5, top_p: 1.0, min_p: 0.0, ..RolloutConfig::SAMPLING };
    let cfg = RolloutConfig { samples: 8, sampling, max_new_tokens: 48, seed: 3, ..RolloutConfig::default() };
    let plain = ChatTemplate::Plain { user: String::new(), assistant: "A:".into() };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    for template in [ChatTemplate::ChatMl { think: Thinking::Skip }, ChatTemplate::ChatMl { think: Thinking::Open }, plain.clone()] {
        let answer = |rows| {
            let mut sampler = RolloutSampler::new(&model, &tok, template.clone(), cfg.clone()).with_rows(rows);
            let replies: Vec<TaskRollouts> = pool.install(|| tasks.iter().map(|t| sampler.rollouts(&Arith, t).unwrap()).collect());
            (replies, sampler.throughput().most_rows)
        };
        let ((rows, together), (one_by_one, alone)) = (answer(true), answer(false));
        assert!(rows == one_by_one, "{template:?}");
        assert_eq!((together, alone), (9, 1), "{template:?}");
        if template == plain {
            // Some replies stopped at a line break, others were cut: rows ended apart.
            let replies: Vec<_> = rows.iter().flat_map(TaskRollouts::replies).collect();
            assert!(replies.iter().any(|r| r.truncated), "some replies are cut");
            assert!(replies.iter().any(|r| !r.truncated && r.tokens.len() < cfg.max_new_tokens), "some replies stop early");
        }
    }
}

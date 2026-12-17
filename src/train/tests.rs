use super::*;
use crate::data::{Collate, Example, SftDataset, TokenDataset, Tokens, IGNORE_TARGET};
use crate::inference::argmax;
use crate::models::TransformerConfig;
use crate::nn::functional as F;
use crate::nn::Param;
use crate::optim::{AdamW, AdamWConfig, ConstantLr, CosineWithWarmup, Sgd, SgdConfig};

/// A freshly initialised ternary model with a vocabulary of 16 tokens.
fn tiny_model(seed: u64) -> Transformer {
    crate::rng::manual_seed(seed);
    let mut cfg = TransformerConfig::new(16, 32, 2, 4, 2, 32);
    cfg.intermediate_size = 64;
    Transformer::new(cfg).unwrap()
}

fn batch_of(examples: &[&Example]) -> Batch {
    Batch::collate(examples.iter().map(|&e| e.clone()).collect())
}

/// Gradients of every parameter (zeros where none was computed).
fn gradients(model: &Transformer) -> Vec<Vec<f32>> {
    model.named_parameters().iter().map(|(_, p)| p.grad().map_or_else(|| vec![0.0; p.numel()], |g| g.to_vec())).collect()
}

fn parameters(model: &Transformer) -> Vec<Vec<f32>> {
    model.named_parameters().iter().map(|(_, p)| p.to_vec()).collect()
}

fn assert_all_close(a: &[Vec<f32>], b: &[Vec<f32>], tol: f32) {
    for (x, y) in a.iter().zip(b) {
        crate::testing::assert_close(x, y, tol);
    }
}

#[test]
fn ternary_model_learns_a_repeating_pattern() {
    crate::rng::manual_seed(42);
    let mut cfg = TransformerConfig::new(8, 32, 2, 4, 2, 32);
    cfg.intermediate_size = 64;
    let model = Transformer::new(cfg).unwrap();
    let tokens: Vec<u32> = (0..2000).map(|i| [1, 2, 3, 4, 5, 6][i % 6]).collect();
    let (train, val) = TokenDataset::from_tokens(tokens, 16).with_stride(5).split(0.1);
    let mut train = DataLoader::new(train, 8).shuffle(0);
    let mut val = DataLoader::new(val, 4);

    let opt = AdamW::for_model(model.named_parameters(), AdamWConfig { lr: 3e-3, weight_decay: 0.0, ..Default::default() });
    let tc = TrainerConfig { max_steps: 120, log_every: 20, eval_every: 60, eval_batches: 4, ..Default::default() };
    let mut trainer = Trainer::new(&model, Box::new(opt), Box::new(ConstantLr(3e-3)), tc);

    let initial = trainer.evaluate(&mut val, 4).loss;
    let mut logs = Vec::new();
    let mut saves = 0;
    trainer
        .fit(&mut train, Some(&mut val), |e| match e {
            TrainEvent::Log(s) => logs.push(s.loss),
            TrainEvent::Eval(_) => {}
            TrainEvent::Save { last, .. } => saves += usize::from(last),
        })
        .unwrap();
    let fin = trainer.evaluate(&mut val, 4).loss;
    assert_eq!(trainer.step(), 120);
    assert_eq!(saves, 1);
    assert!(logs.len() >= 5);
    assert!(fin < 0.25 * initial, "loss did not drop enough: {initial} -> {fin}");
}

/// Step losses and gradient norms, then evaluation losses, of a seeded run
/// set up like `trit train` (AdamW, warmup and cosine decay, clipping) with
/// two accumulated micro-batches of token windows, as logged on one thread
/// before the trainer learnt to mask prompts. The last micro-batch starts
/// the second epoch: the last step and evaluation were logged again when
/// every epoch came to be shuffled with a seed of its own.
const SEEDED_STEPS: [(f32, f32); 12] = [
    (2.88033, 1.9643278),
    (2.8275962, 1.9145776),
    (2.729292, 1.8156097),
    (2.6338825, 1.6119232),
    (2.5377047, 1.3848286),
    (2.452919, 1.3141088),
    (2.393534, 1.21837),
    (2.3603625, 1.3156662),
    (2.3295536, 1.3133824),
    (2.2822123, 1.1108475),
    (2.275108, 1.1955619),
    (2.2483888, 1.1829978),
];
const SEEDED_EVALS: [f32; 2] = [2.401447, 2.2414596];

/// Whether this is the platform that recorded [`SEEDED_STEPS`]: x86-64
/// Linux with the AVX2 and FMA kernels, which reproduces the curve bit for
/// bit. Elsewhere the kernels or the math library can round a value one
/// unit in the last place apart (those of macOS and Windows do), and the
/// optimiser steps carry that to about 2e-4 of the later losses (moving the
/// learning rate by one unit in the last place does the same), so the
/// curve is compared to a relative tolerance of 1e-3 there.
fn recording_platform() -> bool {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        use crate::kernels::ternary::{isa, Isa};
        matches!(isa(), Isa::Avx2 | Isa::AvxVnni) && crate::kernels::half::has_simd()
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        false
    }
}

#[test]
fn seeded_loss_curve_of_token_windows_is_unchanged() {
    // One thread: rayon splits reductions (such as the gradients of norm
    // weights) by the number of threads and by where they steal work, which
    // moves the last bits of the curve.
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let (steps, evals) = pool.install(|| {
        let model = tiny_model(7);
        let tokens: Vec<u32> = (0..600u32).map(|i| (i * 7 + i / 5) % 16).collect();
        let (train, val) = TokenDataset::from_tokens(tokens, 12).with_stride(5).split(0.2);
        let mut train = DataLoader::new(train, 4).shuffle(3);
        let mut val = DataLoader::new(val, 4);
        let opt = AdamW::for_model(model.trainable_parameters(), AdamWConfig { lr: 3e-3, weight_decay: 0.01, ..AdamWConfig::DEFAULT });
        let schedule = CosineWithWarmup { max_lr: 3e-3, min_lr: 3e-4, warmup_steps: 3, total_steps: 12 };
        let tc = TrainerConfig {
            max_steps: 12,
            grad_accum: 2,
            grad_clip: Some(1.0),
            log_every: 1,
            eval_every: 6,
            eval_batches: 2,
            save_every: 0,
        };
        let mut trainer = Trainer::new(&model, Box::new(opt), Box::new(schedule), tc);
        let (mut steps, mut evals) = (Vec::new(), Vec::new());
        trainer
            .fit(&mut train, Some(&mut val), |e| match e {
                TrainEvent::Log(s) => steps.push((s.loss, s.grad_norm, s.tokens)),
                TrainEvent::Eval(e) => evals.push(e.loss),
                TrainEvent::Save { .. } => {}
            })
            .unwrap();
        (steps, evals)
    });
    let exact = recording_platform();
    let close = |a: f32, b: f32| if exact { a.to_bits() == b.to_bits() } else { (a - b).abs() <= 1e-3 * b.abs() };
    assert_eq!(steps.len(), SEEDED_STEPS.len());
    for (i, (&(loss, norm, tokens), &(want_loss, want_norm))) in steps.iter().zip(&SEEDED_STEPS).enumerate() {
        assert!(close(loss, want_loss) && close(norm, want_norm), "step {}: ({loss}, {norm}) != ({want_loss}, {want_norm})", i + 1);
        assert_eq!(tokens, 2 * 4 * 12);
    }
    assert_eq!(evals.len(), SEEDED_EVALS.len());
    assert!(evals.iter().zip(SEEDED_EVALS).all(|(&a, b)| close(a, b)), "{evals:?}");
}

/// `max(x) + ln Σ exp(x - max(x))`.
fn log_sum_exp(row: &[f32]) -> f32 {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    max + row.iter().map(|v| (v - max).exp()).sum::<f32>().ln()
}

#[test]
fn masked_loss_is_the_mean_over_completion_tokens() {
    let model = tiny_model(3);
    let example = Example::new(&[1, 2, 3, 4], &[5, 6, 7]);
    let loss = model.loss(&batch_of(&[&example])).item();
    let logits = no_grad(|| model.forward(&Tokens::single(example.inputs()), None)).to_vec();
    // Positions 3, 4 and 5 read the prompt and predict the completion.
    let manual =
        [(3, 5), (4, 6), (5, 7)].iter().map(|&(row, t)| log_sum_exp(&logits[row * 16..][..16]) - logits[row * 16 + t]).sum::<f32>();
    assert!((loss - manual / 3.0).abs() < 1e-5, "{loss} vs {}", manual / 3.0);
}

/// Shapes of the tensors in the autograd graph of `root`.
fn graph_shapes(root: &Tensor) -> Vec<Vec<usize>> {
    let (mut seen, mut stack, mut shapes) = (std::collections::HashSet::new(), vec![root.clone()], Vec::new());
    while let Some(t) = stack.pop() {
        if seen.insert(t.id()) {
            shapes.push(t.dims().to_vec());
            stack.extend(t.node().into_iter().flat_map(|node| node.inputs.iter().cloned()));
        }
    }
    shapes
}

#[test]
fn loss_runs_the_vocabulary_head_on_the_supervised_span_only() {
    // A vocabulary size that no other dimension of the model has.
    const VOCAB: usize = 23;
    crate::rng::manual_seed(13);
    let mut cfg = TransformerConfig::new(VOCAB, 32, 2, 4, 2, 32);
    cfg.intermediate_size = 64;
    let model = Transformer::new(cfg).unwrap();
    // Targets count at positions 8..10 of the first example, 2..4 of the second.
    let (long_prompt, short_prompt) = (Example::new(&[1; 9], &[5, 6]), Example::new(&[1, 2, 3], &[7, 8]));
    for (examples, rows) in [(vec![long_prompt.clone()], 2), (vec![long_prompt, short_prompt], 2 * 8)] {
        let loss = model.loss(&Batch::collate(examples));
        let logits: Vec<usize> =
            graph_shapes(&loss).iter().filter(|d| d.last() == Some(&VOCAB)).map(|d| d.iter().product::<usize>() / VOCAB).collect();
        assert!(!logits.is_empty() && logits.iter().all(|&n| n == rows), "rows of logits {logits:?}, expected {rows}");
    }
}

#[test]
fn prompt_rows_give_no_gradient() {
    // The cross-entropy leaves ignored rows alone.
    let x = Tensor::randn([4, 16]).requires_grad_();
    F::cross_entropy(&x, &[IGNORE_TARGET, 3, IGNORE_TARGET, 5], Some(IGNORE_TARGET)).backward();
    let grad = x.grad().unwrap().to_vec();
    let row_is_zero = |r: usize| grad[r * 16..][..16].iter().all(|&g| g == 0.0);
    assert_eq!((0..4).map(row_is_zero).collect::<Vec<_>>(), [true, false, true, false]);

    // Gradients of the model are those of the completion rows alone.
    let model = tiny_model(4);
    let example = Example::new(&[1, 2, 3, 4], &[5, 6, 7]);
    model.loss(&batch_of(&[&example])).backward();
    let masked = gradients(&model);
    model.zero_grad();
    let logits = model.forward(&Tokens::single(example.inputs()), None);
    F::cross_entropy(&logits.narrow(1, 3, 3).reshape([3, 16]), &[5, 6, 7], None).backward();
    assert_all_close(&masked, &gradients(&model), 1e-6);

    // An example that is all prompt teaches nothing.
    model.zero_grad();
    let silent = batch_of(&[&Example::new(&[1, 2, 3, 4, 5, 6, 7], &[])]);
    assert_eq!(model.loss(&silent).item(), 0.0);
    model.loss(&silent).backward();
    assert!(gradients(&model).iter().flatten().all(|&g| g == 0.0));
}

#[test]
fn accumulation_weights_micro_batches_by_their_counted_targets() {
    // One target in the first micro-batch, four in the second: the step is
    // the one of both examples in one (padded) batch.
    let short = Example::new(&[1, 2, 3, 4, 5], &[6]);
    let long = Example::new(&[7], &[8, 9, 10, 11]);
    let step = |micro: &[Batch]| {
        let model = tiny_model(5);
        let sgd = Sgd::from_params(model.trainable_parameters(), SgdConfig { lr: 0.5, momentum: 0.0, nesterov: false, weight_decay: 0.0 });
        let cfg = TrainerConfig { grad_clip: None, ..TrainerConfig::DEFAULT };
        let stats = Trainer::new(&model, Box::new(sgd), Box::new(ConstantLr(0.5)), cfg).train_step(micro);
        (stats, parameters(&model))
    };
    let (split, split_params) = step(&[batch_of(&[&short]), batch_of(&[&long])]);
    let (joint, joint_params) = step(&[batch_of(&[&short, &long])]);
    assert!((split.loss - joint.loss).abs() < 1e-5, "{} vs {}", split.loss, joint.loss);
    assert_eq!((split.tokens, joint.tokens), (5 + 4, 2 * 5));
    assert_all_close(&split_params, &joint_params, 1e-5);
    assert_ne!(split_params, parameters(&tiny_model(5)));
}

#[test]
fn tiny_model_learns_a_prompt_to_completion_mapping() {
    // The middle prompt token decides the completion.
    let examples: Vec<Example> = (0..4).map(|k| Example::new(&[1, 4 + k, 2], &[8 + k, 8 + k, 3])).collect();
    let model = tiny_model(11);
    let mut train =
        DataLoader::new(SftDataset::from_examples([examples.clone(), examples.clone()].concat()), 1).shuffle(0).drop_last(false);
    let opt = AdamW::for_model(model.trainable_parameters(), AdamWConfig { lr: 1e-2, weight_decay: 0.0, ..AdamWConfig::DEFAULT });
    let tc = TrainerConfig { max_steps: 150, grad_accum: 4, log_every: 0, ..TrainerConfig::DEFAULT };
    let mut trainer = Trainer::new(&model, Box::new(opt), Box::new(ConstantLr(1e-2)), tc);
    trainer.fit(&mut train, None, |_| {}).unwrap();
    model.eval();
    for e in &examples {
        let mut ids = e.prompt().to_vec();
        for _ in 0..e.completion().len() {
            let logits = no_grad(|| model.forward(&Tokens::single(&ids), None)).to_vec();
            ids.push(argmax(&logits[logits.len() - 16..]));
        }
        assert_eq!(&ids[e.prompt_len..], e.completion(), "prompt {:?}", e.prompt());
    }
}

/// One parameter whose gradient is NaN on every batch.
struct NanGradient(Tensor);

impl Module for NanGradient {
    fn own_params(&self) -> Vec<Param> {
        vec![Param::dense("w", &self.0)]
    }
}

impl LossModel for NanGradient {
    fn loss(&self, _: &Batch) -> Tensor {
        self.0.mul_scalar(f32::NAN).sum()
    }
}

/// Fit for up to `max_steps`; returns the result, the final step, the
/// logged steps and the number of save events.
fn fit_nan(model: &NanGradient, max_steps: u64) -> (Result<()>, u64, Vec<u64>, usize) {
    let mut data = DataLoader::new(TokenDataset::from_tokens((0..64).collect(), 4), 2);
    let opt = AdamW::from_params(model.named_parameters(), AdamWConfig::default());
    let tc = TrainerConfig { max_steps, log_every: 1, ..Default::default() };
    let mut trainer = Trainer::new(model, Box::new(opt), Box::new(ConstantLr(1e-2)), tc);
    let (mut logged, mut saves) = (Vec::new(), 0);
    let result = trainer.fit(&mut data, None, |e| match e {
        TrainEvent::Log(s) => logged.push(s.step),
        TrainEvent::Eval(_) => {}
        TrainEvent::Save { .. } => saves += 1,
    });
    (result, trainer.step(), logged, saves)
}

#[test]
fn nonfinite_steps_are_skipped_but_counted() {
    let model = NanGradient(Tensor::from_vec(vec![1.0, 2.0], [2]).requires_grad_());
    // A short run reaches its step budget: every step counts once, and the
    // weights keep their last finite values.
    let (result, step, logged, saves) = fit_nan(&model, 5);
    assert!(result.is_ok());
    assert_eq!((step, saves), (5, 1));
    assert_eq!(logged, vec![1, 2, 3, 4, 5]);
    assert_eq!(model.0.to_vec(), vec![1.0, 2.0]);

    // A longer one stops as diverged, without the final save.
    let (result, step, logged, saves) = fit_nan(&model, 1000);
    assert!(result.unwrap_err().to_string().contains("diverged"));
    assert_eq!((step, saves), (MAX_NONFINITE_STEPS, 0));
    assert_eq!(logged.last(), Some(&MAX_NONFINITE_STEPS));
}

#[test]
fn frozen_model_is_an_error_not_a_panic() {
    let model = NanGradient(Tensor::from_vec(vec![1.0], [1]));
    let (result, step, logged, saves) = fit_nan(&model, 3);
    assert!(result.unwrap_err().to_string().contains("nothing to train"));
    assert_eq!((step, logged.len(), saves), (0, 0, 0));
}

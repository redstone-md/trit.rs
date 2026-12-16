use super::*;
use crate::data::TokenDataset;
use crate::models::TransformerConfig;
use crate::nn::Param;
use crate::optim::{AdamW, AdamWConfig, ConstantLr, CosineWithWarmup};

/// A freshly initialised ternary model with a vocabulary of 16 tokens.
fn tiny_model(seed: u64) -> Transformer {
    crate::rng::manual_seed(seed);
    let mut cfg = TransformerConfig::new(16, 32, 2, 4, 2, 32);
    cfg.intermediate_size = 64;
    Transformer::new(cfg).unwrap()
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
/// two accumulated micro-batches of token windows, as logged before the
/// trainer learnt to mask prompts.
const SEEDED_STEPS: [(f32, f32); 12] = [
    (2.88033, 1.9643278),
    (2.8275962, 1.9145776),
    (2.729292, 1.8156097),
    (2.6338825, 1.6119232),
    (2.5377047, 1.3848286),
    (2.452919, 1.3141088),
    (2.3935337, 1.21837),
    (2.3603625, 1.3156662),
    (2.3295536, 1.3133825),
    (2.2822123, 1.1108475),
    (2.275108, 1.1955619),
    (2.2518957, 1.1920178),
];
const SEEDED_EVALS: [f32; 2] = [2.401447, 2.241856];

#[test]
fn seeded_loss_curve_of_token_windows_is_unchanged() {
    let model = tiny_model(7);
    let tokens: Vec<u32> = (0..600u32).map(|i| (i * 7 + i / 5) % 16).collect();
    let (train, val) = TokenDataset::from_tokens(tokens, 12).with_stride(5).split(0.2);
    let mut train = DataLoader::new(train, 4).shuffle(3);
    let mut val = DataLoader::new(val, 4);
    let opt = AdamW::for_model(model.trainable_parameters(), AdamWConfig { lr: 3e-3, weight_decay: 0.01, ..AdamWConfig::DEFAULT });
    let schedule = CosineWithWarmup { max_lr: 3e-3, min_lr: 3e-4, warmup_steps: 3, total_steps: 12 };
    let tc =
        TrainerConfig { max_steps: 12, grad_accum: 2, grad_clip: Some(1.0), log_every: 1, eval_every: 6, eval_batches: 2, save_every: 0 };
    let mut trainer = Trainer::new(&model, Box::new(opt), Box::new(schedule), tc);
    let (mut steps, mut evals) = (Vec::new(), Vec::new());
    trainer
        .fit(&mut train, Some(&mut val), |e| match e {
            TrainEvent::Log(s) => steps.push((s.loss, s.grad_norm, s.tokens)),
            TrainEvent::Eval(e) => evals.push(e.loss),
            TrainEvent::Save { .. } => {}
        })
        .unwrap();
    // The same machine reproduces the curve bit for bit; the tolerance
    // allows for kernels of other instruction sets.
    let close = |a: f32, b: f32| (a - b).abs() <= 1e-5 * b.abs();
    assert_eq!(steps.len(), SEEDED_STEPS.len());
    for (i, (&(loss, norm, tokens), &(want_loss, want_norm))) in steps.iter().zip(&SEEDED_STEPS).enumerate() {
        assert!(close(loss, want_loss) && close(norm, want_norm), "step {}: ({loss}, {norm}) != ({want_loss}, {want_norm})", i + 1);
        assert_eq!(tokens, 2 * 4 * 12);
    }
    assert_eq!(evals.len(), SEEDED_EVALS.len());
    assert!(evals.iter().zip(SEEDED_EVALS).all(|(&a, b)| close(a, b)), "{evals:?}");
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

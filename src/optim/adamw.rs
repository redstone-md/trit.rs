//! AdamW with decoupled weight decay.

use rayon::prelude::*;

use super::{GradientOptimizer, UpdateRule};

#[derive(Debug, Clone, Copy)]
pub struct AdamWConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
}

impl AdamWConfig {
    /// Defaults tuned for small ternary transformers.
    pub const DEFAULT: Self = Self { lr: 2e-3, beta1: 0.9, beta2: 0.95, eps: 1e-8, weight_decay: 0.1 };
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Adam with decoupled weight decay (Loshchilov & Hutter).
pub type AdamW = GradientOptimizer<AdamWConfig>;

/// Bias corrections of one Adam step.
#[derive(Clone, Copy)]
pub struct AdamStep {
    bc1: f32,
    bc2_sqrt: f32,
}

impl UpdateRule for AdamWConfig {
    const SLOTS: &'static [&'static str] = &["exp_avg", "exp_avg_sq"];
    type StepConstants = AdamStep;

    fn learning_rate(&self) -> f32 {
        self.lr
    }

    fn set_learning_rate(&mut self, lr: f32) {
        self.lr = lr;
    }

    fn weight_decay(&self) -> f32 {
        self.weight_decay
    }

    fn begin_step(&self, t: u64) -> AdamStep {
        let t = t as i32;
        AdamStep { bc1: 1.0 - self.beta1.powi(t), bc2_sqrt: (1.0 - self.beta2.powi(t)).sqrt() }
    }

    fn update(&self, k: &AdamStep, lr: f32, weight_decay: f32, w: &mut [f32], g: &[f32], slots: &mut [Vec<f32>]) {
        let c = *self;
        let decay = 1.0 - lr * weight_decay;
        let step = lr / k.bc1;
        let [m, v] = slots else { unreachable!("AdamW keeps two slots") };
        w.par_iter_mut().zip(m.par_iter_mut()).zip(v.par_iter_mut()).zip(g.par_iter()).for_each(|(((w, m), v), &g)| {
            *m = c.beta1 * *m + (1.0 - c.beta1) * g;
            *v = c.beta2 * *v + (1.0 - c.beta2) * g * g;
            *w = *w * decay - step * *m / (v.sqrt() / k.bc2_sqrt + c.eps);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optim::Optimizer;
    use crate::tensor::Tensor;

    #[test]
    fn minimises_quadratic() {
        let x = Tensor::from_vec(vec![3.0, -2.0], [2]).requires_grad_();
        let mut opt = AdamW::from_params(vec![("x".into(), x.clone())], AdamWConfig { lr: 0.1, weight_decay: 0.0, ..Default::default() });
        for _ in 0..300 {
            opt.zero_grad();
            x.square().sum().backward();
            opt.step();
        }
        assert!(x.data().iter().all(|v| v.abs() < 1e-2), "{:?}", x.to_vec());
    }

    #[test]
    fn state_roundtrip() {
        let x = Tensor::ones([3]).requires_grad_();
        let params = vec![("x".to_string(), x.clone())];
        let mut a = AdamW::from_params(params.clone(), AdamWConfig::default());
        x.square().sum().backward();
        a.step();
        let mut b = AdamW::from_params(params, AdamWConfig::default());
        b.load_state_dict(&a.state_dict()).unwrap();
        assert_eq!(b.steps(), 1);
        assert_eq!(b.state_dict()["x.exp_avg"].to_vec(), a.state_dict()["x.exp_avg"].to_vec());
    }

    #[test]
    fn decoupled_decay_without_gradient_signal() {
        let x = Tensor::ones([1]).requires_grad_();
        x.set_grad(Some(vec![0.0]));
        let mut opt = AdamW::from_params(vec![("x".into(), x.clone())], AdamWConfig { lr: 0.1, weight_decay: 0.5, ..Default::default() });
        opt.step();
        assert!((x.item() - 0.95).abs() < 1e-6);
    }
}

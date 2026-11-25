//! Stochastic gradient descent with momentum and Nesterov acceleration.

use rayon::prelude::*;

use super::{GradientOptimizer, UpdateRule};

#[derive(Debug, Clone, Copy)]
pub struct SgdConfig {
    pub lr: f32,
    pub momentum: f32,
    pub nesterov: bool,
    pub weight_decay: f32,
}

impl Default for SgdConfig {
    fn default() -> Self {
        Self { lr: 1e-2, momentum: 0.0, nesterov: false, weight_decay: 0.0 }
    }
}

/// Stochastic gradient descent with optional (Nesterov) momentum.
pub type Sgd = GradientOptimizer<SgdConfig>;

impl UpdateRule for SgdConfig {
    const SLOTS: &'static [&'static str] = &["momentum"];
    type StepConstants = ();

    fn learning_rate(&self) -> f32 {
        self.lr
    }

    fn set_learning_rate(&mut self, lr: f32) {
        self.lr = lr;
    }

    fn weight_decay(&self) -> f32 {
        self.weight_decay
    }

    fn begin_step(&self, _t: u64) {}

    fn update(&self, _k: &(), lr: f32, weight_decay: f32, w: &mut [f32], g: &[f32], slots: &mut [Vec<f32>]) {
        let c = *self;
        let buf = &mut slots[0];
        w.par_iter_mut().zip(buf.par_iter_mut()).zip(g.par_iter()).for_each(|((w, b), &g)| {
            let g = g + weight_decay * *w;
            let update = if c.momentum > 0.0 {
                *b = c.momentum * *b + g;
                if c.nesterov {
                    g + c.momentum * *b
                } else {
                    *b
                }
            } else {
                g
            };
            *w -= lr * update;
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optim::Optimizer;
    use crate::tensor::Tensor;

    #[test]
    fn momentum_sgd_converges() {
        let x = Tensor::from_vec(vec![5.0], [1]).requires_grad_();
        let mut opt =
            Sgd::from_params(vec![("x".into(), x.clone())], SgdConfig { lr: 0.05, momentum: 0.9, nesterov: true, weight_decay: 0.0 });
        for _ in 0..200 {
            opt.zero_grad();
            x.square().sum().backward();
            opt.step();
        }
        assert!(x.item().abs() < 1e-3);
    }
}

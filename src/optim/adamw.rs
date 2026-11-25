//! AdamW with decoupled weight decay.

use rayon::prelude::*;

use super::{for_each_with_grad, group_params, Optimizer, ParamGroup, SlotState};
use crate::nn::StateDict;
use crate::tensor::Tensor;
use crate::Result;

#[derive(Debug, Clone, Copy)]
pub struct AdamWConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self { lr: 1e-3, beta1: 0.9, beta2: 0.95, eps: 1e-8, weight_decay: 0.1 }
    }
}

/// Adam with decoupled weight decay (Loshchilov & Hutter).
pub struct AdamW {
    groups: Vec<ParamGroup>,
    cfg: AdamWConfig,
    state: SlotState,
}

impl AdamW {
    pub fn new(groups: Vec<ParamGroup>, cfg: AdamWConfig) -> Self {
        Self { groups, cfg, state: SlotState::new(&["exp_avg", "exp_avg_sq"]) }
    }

    /// Single group with the configured weight decay applied to every parameter.
    pub fn from_params(params: Vec<(String, Tensor)>, cfg: AdamWConfig) -> Self {
        Self::new(vec![ParamGroup::new(params, cfg.weight_decay)], cfg)
    }

    pub fn config(&self) -> &AdamWConfig {
        &self.cfg
    }
}

impl Optimizer for AdamW {
    fn step(&mut self) {
        let t = self.state.advance() as i32;
        let c = self.cfg;
        let bc1 = 1.0 - c.beta1.powi(t);
        let bc2_sqrt = (1.0 - c.beta2.powi(t)).sqrt();
        let state = &mut self.state;
        for_each_with_grad(&self.groups, |group, name, p| {
            let lr = c.lr * group.lr_scale;
            let decay = 1.0 - lr * group.weight_decay;
            let step = lr / bc1;
            let slots = state.get(name, p.numel());
            let (m, rest) = slots.split_first_mut().expect("two slots");
            let v = &mut rest[0];
            let mut data = p.data_mut();
            p.with_grad(|g| {
                data.par_iter_mut().zip(m.par_iter_mut()).zip(v.par_iter_mut()).zip(g.par_iter()).for_each(|(((w, m), v), &g)| {
                    *m = c.beta1 * *m + (1.0 - c.beta1) * g;
                    *v = c.beta2 * *v + (1.0 - c.beta2) * g * g;
                    *w = *w * decay - step * *m / (v.sqrt() / bc2_sqrt + c.eps);
                });
            });
        });
    }

    fn zero_grad(&self) {
        self.groups.iter().flat_map(|g| &g.params).for_each(|(_, t)| t.zero_grad());
    }

    fn learning_rate(&self) -> f32 {
        self.cfg.lr
    }

    fn set_learning_rate(&mut self, lr: f32) {
        self.cfg.lr = lr;
    }

    fn steps(&self) -> u64 {
        self.state.step()
    }

    fn state_dict(&self) -> StateDict {
        self.state.to_state_dict()
    }

    fn load_state_dict(&mut self, state: &StateDict) -> Result<()> {
        self.state.load(state, &group_params(&self.groups))
    }

    fn parameters(&self) -> Vec<Tensor> {
        group_params(&self.groups).into_iter().map(|(_, t)| t).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

//! Stochastic gradient descent with momentum and Nesterov acceleration.

use rayon::prelude::*;

use super::{for_each_with_grad, group_params, Optimizer, ParamGroup, SlotState};
use crate::nn::StateDict;
use crate::tensor::Tensor;
use crate::Result;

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

pub struct Sgd {
    groups: Vec<ParamGroup>,
    cfg: SgdConfig,
    state: SlotState,
}

impl Sgd {
    pub fn new(groups: Vec<ParamGroup>, cfg: SgdConfig) -> Self {
        Self { groups, cfg, state: SlotState::new(&["momentum"]) }
    }

    pub fn from_params(params: Vec<(String, Tensor)>, cfg: SgdConfig) -> Self {
        Self::new(vec![ParamGroup::new(params, cfg.weight_decay)], cfg)
    }
}

impl Optimizer for Sgd {
    fn step(&mut self) {
        self.state.advance();
        let c = self.cfg;
        let state = &mut self.state;
        for_each_with_grad(&self.groups, |group, name, p| {
            let lr = c.lr * group.lr_scale;
            let wd = group.weight_decay;
            let buf = &mut state.get(name, p.numel())[0];
            let mut data = p.data_mut();
            p.with_grad(|g| {
                data.par_iter_mut().zip(buf.par_iter_mut()).zip(g.par_iter()).for_each(|((w, b), &g)| {
                    let g = g + wd * *w;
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

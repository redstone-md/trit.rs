//! Generic first-order optimiser: parameter groups, per-parameter state and
//! the `Optimizer` bookkeeping live here once; concrete algorithms only
//! provide an [`UpdateRule`].

use super::{Optimizer, ParamGroup, SlotState};
use crate::nn::StateDict;
use crate::tensor::Tensor;
use crate::Result;

/// The per-element update of an optimisation algorithm.
pub trait UpdateRule: Copy + Send + 'static {
    /// Names of the state buffers kept per parameter (e.g. Adam moments).
    const SLOTS: &'static [&'static str];

    /// Constants shared by all parameters of one step (e.g. bias corrections).
    type StepConstants: Copy + Send + Sync;

    fn learning_rate(&self) -> f32;

    fn set_learning_rate(&mut self, lr: f32);

    /// Default weight decay for single-group construction.
    fn weight_decay(&self) -> f32;

    /// Prepare step `t` (1-based).
    fn begin_step(&self, t: u64) -> Self::StepConstants;

    /// Update `weights` in place from `grad`, using the parameter's `slots`.
    fn update(&self, k: &Self::StepConstants, lr: f32, weight_decay: f32, weights: &mut [f32], grad: &[f32], slots: &mut [Vec<f32>]);
}

/// A first-order optimiser driven by an [`UpdateRule`].
pub struct GradientOptimizer<R: UpdateRule> {
    groups: Vec<ParamGroup>,
    rule: R,
    state: SlotState,
}

impl<R: UpdateRule> GradientOptimizer<R> {
    pub fn new(groups: Vec<ParamGroup>, rule: R) -> Self {
        Self { groups, rule, state: SlotState::new(R::SLOTS) }
    }

    /// One group, decaying every parameter with the rule's weight decay.
    pub fn from_params(params: Vec<(String, Tensor)>, rule: R) -> Self {
        Self::new(vec![ParamGroup::new(params, rule.weight_decay())], rule)
    }

    /// Transformer default: decay matrices only (see [`ParamGroup::split_decay`]).
    pub fn for_model(params: Vec<(String, Tensor)>, rule: R) -> Self {
        Self::new(ParamGroup::split_decay(params, rule.weight_decay()), rule)
    }

    pub fn config(&self) -> &R {
        &self.rule
    }

    fn named(&self) -> Vec<(String, Tensor)> {
        self.groups.iter().flat_map(|g| g.params.iter().cloned()).collect()
    }
}

impl<R: UpdateRule> Optimizer for GradientOptimizer<R> {
    fn step(&mut self) {
        let k = self.rule.begin_step(self.state.advance());
        let rule = self.rule;
        for group in &self.groups {
            let lr = rule.learning_rate() * group.lr_scale;
            for (name, p) in &group.params {
                // Parameters without a gradient (frozen or unused) get no state.
                if p.with_grad(|_| ()).is_none() {
                    continue;
                }
                let slots = self.state.get(name, p.numel());
                let mut weights = p.data_mut();
                p.with_grad(|g| rule.update(&k, lr, group.weight_decay, &mut weights, g, slots));
            }
        }
    }

    fn zero_grad(&self) {
        self.groups.iter().flat_map(|g| &g.params).for_each(|(_, t)| t.zero_grad());
    }

    fn learning_rate(&self) -> f32 {
        self.rule.learning_rate()
    }

    fn set_learning_rate(&mut self, lr: f32) {
        self.rule.set_learning_rate(lr);
    }

    fn steps(&self) -> u64 {
        self.state.step()
    }

    fn set_steps(&mut self, steps: u64) {
        self.state.set_step(steps);
    }

    fn state_dict(&self) -> StateDict {
        self.state.to_state_dict()
    }

    fn load_state_dict(&mut self, state: &StateDict) -> Result<()> {
        self.state.load(state, &self.named())
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.named().into_iter().map(|(_, t)| t).collect()
    }
}

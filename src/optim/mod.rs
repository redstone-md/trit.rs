//! Optimisers, learning-rate schedules and gradient clipping (`torch.optim`).

mod adamw;
mod gradient;
mod scheduler;
mod sgd;

use std::collections::BTreeMap;

pub use adamw::{AdamW, AdamWConfig};
pub use gradient::{GradientOptimizer, UpdateRule};
pub use scheduler::{ConstantLr, CosineWithWarmup, LinearWithWarmup, LrScheduler};
pub use sgd::{Sgd, SgdConfig};

use rayon::prelude::*;

use crate::nn::StateDict;
use crate::tensor::Tensor;
use crate::{bail, Result, TritError};

/// Parameters sharing hyper-parameters.
#[derive(Clone)]
pub struct ParamGroup {
    pub params: Vec<(String, Tensor)>,
    pub weight_decay: f32,
    /// Multiplier applied to the optimiser's learning rate.
    pub lr_scale: f32,
}

impl ParamGroup {
    pub fn new(params: Vec<(String, Tensor)>, weight_decay: f32) -> Self {
        Self { params, weight_decay, lr_scale: 1.0 }
    }

    /// Standard transformer split: decay matrices, never decay vectors
    /// (norm weights, biases).
    pub fn split_decay(params: Vec<(String, Tensor)>, weight_decay: f32) -> Vec<ParamGroup> {
        let (decay, no_decay): (Vec<_>, Vec<_>) = params.into_iter().partition(|(_, t)| t.ndim() >= 2);
        [Self::new(decay, weight_decay), Self::new(no_decay, 0.0)].into_iter().filter(|g| !g.params.is_empty()).collect()
    }
}

/// Common optimiser interface.
pub trait Optimizer: Send {
    /// Apply one update using the accumulated gradients.
    fn step(&mut self);

    /// Clear the gradients of all managed parameters.
    fn zero_grad(&self);

    fn learning_rate(&self) -> f32;

    fn set_learning_rate(&mut self, lr: f32);

    /// Number of updates performed so far.
    fn steps(&self) -> u64;

    /// Set the update count without touching weights or moments: counts a
    /// skipped update, or continues a run whose moments were not saved.
    fn set_steps(&mut self, steps: u64);

    /// Serialisable optimiser state.
    fn state_dict(&self) -> StateDict;

    fn load_state_dict(&mut self, state: &StateDict) -> Result<()>;

    /// All managed parameters.
    fn parameters(&self) -> Vec<Tensor>;
}

/// Per-parameter state buffers (e.g. Adam moments) keyed by parameter name.
pub(crate) struct SlotState {
    slot_names: &'static [&'static str],
    slots: BTreeMap<String, Vec<Vec<f32>>>,
    step: u64,
}

impl SlotState {
    pub fn new(slot_names: &'static [&'static str]) -> Self {
        Self { slot_names, slots: BTreeMap::new(), step: 0 }
    }

    pub fn step(&self) -> u64 {
        self.step
    }

    pub fn set_step(&mut self, step: u64) {
        self.step = step;
    }

    pub fn advance(&mut self) -> u64 {
        self.step += 1;
        self.step
    }

    /// Buffers for `name`, zero-initialised on first use.
    pub fn get(&mut self, name: &str, numel: usize) -> &mut [Vec<f32>] {
        let n = self.slot_names.len();
        self.slots.entry(name.to_string()).or_insert_with(|| vec![vec![0.0; numel]; n])
    }

    pub fn to_state_dict(&self) -> StateDict {
        let mut sd = StateDict::new();
        sd.insert("step".into(), Tensor::scalar(self.step as f32));
        for (param, bufs) in &self.slots {
            for (slot, buf) in self.slot_names.iter().zip(bufs) {
                sd.insert(format!("{param}.{slot}"), Tensor::from_vec(buf.clone(), buf.len()));
            }
        }
        sd
    }

    pub fn load(&mut self, sd: &StateDict, params: &[(String, Tensor)]) -> Result<()> {
        let step = sd.get("step").ok_or_else(|| TritError::MissingTensor("step".into()))?;
        let [count] = step.data()[..] else { bail!(Shape, "optimizer state 'step' must be a single value, got {}", step.shape()) };
        if !(count >= 0.0 && count.is_finite()) {
            bail!(Format, "optimizer state 'step' holds {count}, not a step count");
        }
        self.step = count as u64;
        self.slots.clear();
        for (name, t) in params {
            let bufs: Option<Vec<Vec<f32>>> = self.slot_names.iter().map(|s| sd.get(&format!("{name}.{s}")).map(Tensor::to_vec)).collect();
            if let Some(bufs) = bufs {
                if bufs.iter().any(|b| b.len() != t.numel()) {
                    bail!(Shape, "optimizer state for '{name}' has the wrong size");
                }
                self.slots.insert(name.clone(), bufs);
            }
        }
        Ok(())
    }
}

/// Global L2 norm of all gradients.
pub fn grad_norm(params: &[Tensor]) -> f32 {
    params.iter().filter_map(|p| p.with_grad(|g| g.par_iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>())).sum::<f64>().sqrt() as f32
}

/// Rescale gradients so their global norm is at most `max_norm`; returns the
/// norm before clipping (`torch.nn.utils.clip_grad_norm_`).
pub fn clip_grad_norm(params: &[Tensor], max_norm: f32) -> f32 {
    let norm = grad_norm(params);
    if norm.is_finite() && norm > max_norm {
        let scale = max_norm / (norm + 1e-6);
        for p in params {
            p.with_grad_mut(|g| g.par_iter_mut().for_each(|v| *v *= scale));
        }
    }
    norm
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipping_bounds_norm() {
        let p = Tensor::zeros([4]).requires_grad_();
        p.set_grad(Some(vec![3.0, 4.0, 0.0, 0.0]));
        assert_eq!(clip_grad_norm(std::slice::from_ref(&p), 1.0), 5.0);
        assert!((grad_norm(&[p]) - 1.0).abs() < 1e-4);
    }

    /// The step counter of a resumed checkpoint is untrusted input: a
    /// non-scalar or negative value is an error, not an assertion panic.
    #[test]
    fn malformed_step_state_is_rejected() {
        let mut state = SlotState::new(&["m"]);
        let steps = [Tensor::scalar(3.0), Tensor::zeros([0]), Tensor::zeros([2]), Tensor::scalar(-1.0), Tensor::scalar(f32::NAN)];
        for (i, step) in steps.into_iter().enumerate() {
            let sd = StateDict::from([("step".to_string(), step)]);
            assert_eq!(state.load(&sd, &[]).is_ok(), i == 0, "{:?}", sd["step"].to_vec());
        }
        assert_eq!(state.step(), 3, "rejected states leave the step alone");
    }

    #[test]
    fn decay_split() {
        let w = Tensor::zeros([2, 2]);
        let b = Tensor::zeros([2]);
        let groups = ParamGroup::split_decay(vec![("w".into(), w), ("b".into(), b)], 0.1);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].weight_decay, 0.1);
        assert_eq!(groups[1].params[0].0, "b");
    }
}

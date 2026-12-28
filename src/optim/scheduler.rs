//! Learning-rate schedules.

use std::f32::consts::PI;

/// Learning rate as a function of the optimiser step.
pub trait LrScheduler: Send {
    fn lr(&self, step: u64) -> f32;
}

/// Fixed learning rate.
#[derive(Debug, Clone, Copy)]
pub struct ConstantLr(pub f32);

impl LrScheduler for ConstantLr {
    fn lr(&self, _step: u64) -> f32 {
        self.0
    }
}

/// Fraction of linear warmup completed at `step` (1 after warmup).
fn warmup_factor(step: u64, warmup: u64) -> Option<f32> {
    (step < warmup).then(|| (step + 1) as f32 / warmup as f32)
}

/// Progress through the decay phase in `[0, 1]`.
fn decay_progress(step: u64, warmup: u64, total: u64) -> f32 {
    let span = total.saturating_sub(warmup).max(1);
    (step.saturating_sub(warmup) as f32 / span as f32).min(1.0)
}

/// Linear warmup followed by cosine decay to `min_lr`.
#[derive(Debug, Clone, Copy)]
pub struct CosineWithWarmup {
    pub max_lr: f32,
    pub min_lr: f32,
    pub warmup_steps: u64,
    pub total_steps: u64,
}

impl CosineWithWarmup {
    /// `warmup` steps, at most a quarter of `total`: a short run reaches its
    /// peak learning rate and spends most of its steps decaying from it.
    pub fn capped_warmup(warmup: u64, total: u64) -> u64 {
        warmup.min(total / 4)
    }
}

impl LrScheduler for CosineWithWarmup {
    fn lr(&self, step: u64) -> f32 {
        if let Some(f) = warmup_factor(step, self.warmup_steps) {
            return self.max_lr * f;
        }
        let p = decay_progress(step, self.warmup_steps, self.total_steps);
        self.min_lr + 0.5 * (self.max_lr - self.min_lr) * (1.0 + (PI * p).cos())
    }
}

/// Linear warmup followed by linear decay to `min_lr`.
#[derive(Debug, Clone, Copy)]
pub struct LinearWithWarmup {
    pub max_lr: f32,
    pub min_lr: f32,
    pub warmup_steps: u64,
    pub total_steps: u64,
}

impl LrScheduler for LinearWithWarmup {
    fn lr(&self, step: u64) -> f32 {
        if let Some(f) = warmup_factor(step, self.warmup_steps) {
            return self.max_lr * f;
        }
        let p = decay_progress(step, self.warmup_steps, self.total_steps);
        self.max_lr + (self.min_lr - self.max_lr) * p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_shape() {
        let s = CosineWithWarmup { max_lr: 1.0, min_lr: 0.1, warmup_steps: 10, total_steps: 110 };
        assert!((s.lr(0) - 0.1).abs() < 1e-6);
        assert!((s.lr(9) - 1.0).abs() < 1e-6);
        assert!((s.lr(10) - 1.0).abs() < 1e-6);
        assert!((s.lr(60) - 0.55).abs() < 1e-4);
        assert!((s.lr(500) - 0.1).abs() < 1e-6);
    }

    #[test]
    fn linear_shape() {
        let s = LinearWithWarmup { max_lr: 1.0, min_lr: 0.0, warmup_steps: 0, total_steps: 100 };
        assert!((s.lr(50) - 0.5).abs() < 1e-6);
        assert_eq!(ConstantLr(0.3).lr(1000), 0.3);
    }
}

//! LoRA (Low-Rank Adaptation) fine-tuning engine.
//!
//! Frozen ternary weights with trainable low-rank adapters.
//! Memory-efficient: only LoRA parameters are in fp32.

use crate::quant::TernaryMatrix;
use crate::model::ModelConfig;
use crate::gemm;

/// LoRA adapter for a single linear layer
#[derive(Debug, Clone)]
pub struct LoRAAdapter {
    /// A matrix: [in_dim, rank] — initialized with Kaiming uniform
    pub a: Vec<f32>,
    /// B matrix: [rank, out_dim] — initialized to zero
    pub b: Vec<f32>,
    /// Rank
    pub rank: usize,
    /// Input dimension
    pub in_dim: usize,
    /// Output dimension
    pub out_dim: usize,
    /// Scaling factor: alpha / rank
    pub alpha: f32,
}

impl LoRAAdapter {
    /// Create a new LoRA adapter
    pub fn new(in_dim: usize, out_dim: usize, rank: usize, alpha: f32) -> Self {
        let scale = alpha / rank as f32;

        // Kaiming uniform for A
        let fan_in = in_dim as f32;
        let std = (2.0 / fan_in).sqrt();
        let a: Vec<f32> = (0..in_dim * rank)
            .map(|_| {
                let u = rand::random::<f32>();
                (u * 2.0 - 1.0) * std * 3.0_f32.sqrt()
            })
            .collect();

        // Zero init for B
        let b = vec![0.0; rank * out_dim];

        Self {
            a,
            b,
            rank,
            in_dim,
            out_dim,
            alpha: scale,
        }
    }

    /// Forward pass: output = input × A × B × scale
    ///
    /// input: [batch, in_dim]
    /// output: [batch, out_dim]
    pub fn forward(&self, input: &[f32], output: &mut [f32], batch_size: usize) {
        assert_eq!(input.len(), batch_size * self.in_dim);
        assert_eq!(output.len(), batch_size * self.out_dim);

        // intermediate = input × A: [batch, rank]
        let mut intermediate = vec![0.0f32; batch_size * self.rank];

        for b in 0..batch_size {
            for r in 0..self.rank {
                let mut sum = 0.0f32;
                for i in 0..self.in_dim {
                    sum += input[b * self.in_dim + i] * self.a[i * self.rank + r];
                }
                intermediate[b * self.rank + r] = sum;
            }
        }

        // output = intermediate × B × scale: [batch, out_dim]
        for b in 0..batch_size {
            for o in 0..self.out_dim {
                let mut sum = 0.0f32;
                for r in 0..self.rank {
                    sum += intermediate[b * self.rank + r] * self.b[r * self.out_dim + o];
                }
                output[b * self.out_dim + o] = sum * self.alpha;
            }
        }
    }

    /// Get number of trainable parameters
    pub fn num_params(&self) -> usize {
        self.in_dim * self.rank + self.rank * self.out_dim
    }

    /// Get memory usage in bytes (fp32)
    pub fn memory_usage(&self) -> usize {
        self.num_params() * 4
    }
}

/// LoRA-adapted linear layer
///
/// Combines frozen ternary weights with LoRA adapter:
/// output = XNOR(input, frozen_weights) * scale + LoRA(input)
#[derive(Debug)]
pub struct LoRALayer {
    /// Frozen ternary weights
    pub frozen: TernaryMatrix,
    /// LoRA adapter
    pub adapter: LoRAAdapter,
}

impl LoRALayer {
    /// Create a new LoRA layer
    pub fn new(frozen: TernaryMatrix, rank: usize, alpha: f32) -> Self {
        let (rows, cols) = frozen.shape();
        let adapter = LoRAAdapter::new(cols, rows, rank, alpha);

        Self { frozen, adapter }
    }

    /// Forward pass
    pub fn forward(&self, input: &[f32], output: &mut [f32], batch_size: usize) {
        let (rows, cols) = self.frozen.shape();

        // Frozen path: XNOR + scale
        // For batch processing, we do one sample at a time
        for b in 0..batch_size {
            let input_slice = &input[b * cols..(b + 1) * cols];
            let output_slice = &mut output[b * rows..(b + 1) * rows];

            // Quantize input for GEMM
            let input_matrix = TernaryMatrix::quantize(input_slice, 1, cols).unwrap();

            // GEMM with frozen weights
            gemm::gemm_ternary_scalar(&input_matrix, &self.frozen, output_slice);
        }

        // LoRA path
        let mut lora_output = vec![0.0f32; batch_size * rows];
        self.adapter.forward(input, &mut lora_output, batch_size);

        // Combine: frozen + lora
        for i in 0..output.len() {
            output[i] += lora_output[i];
        }
    }

    /// Get total parameters (frozen + trainable)
    pub fn total_params(&self) -> (usize, usize) {
        let frozen_params = self.frozen.len();
        let trainable_params = self.adapter.num_params();
        (frozen_params, trainable_params)
    }
}

/// LoRA model configuration
#[derive(Debug, Clone)]
pub struct LoRAConfig {
    /// LoRA rank
    pub rank: usize,
    /// LoRA alpha (scaling = alpha / rank)
    pub alpha: f32,
    /// Learning rate
    pub learning_rate: f32,
    /// Beta1 for AdamW
    pub beta1: f32,
    /// Beta2 for AdamW
    pub beta2: f32,
    /// Weight decay
    pub weight_decay: f32,
    /// Number of training epochs
    pub epochs: u32,
    /// Batch size
    pub batch_size: usize,
    /// Gradient accumulation steps
    pub grad_accum_steps: usize,
}

impl Default for LoRAConfig {
    fn default() -> Self {
        Self {
            rank: 16,
            alpha: 32.0,
            learning_rate: 1e-4,
            beta1: 0.9,
            beta2: 0.999,
            weight_decay: 0.01,
            epochs: 3,
            batch_size: 4,
            grad_accum_steps: 1,
        }
    }
}

/// AdamW optimizer state for LoRA parameters
#[derive(Debug)]
pub struct AdamWState {
    /// First moment (momentum)
    pub m: Vec<f32>,
    /// Second moment (variance)
    pub v: Vec<f32>,
    /// Timestep
    pub t: u64,
}

impl AdamWState {
    /// Create new state initialized to zeros
    pub fn new(num_params: usize) -> Self {
        Self {
            m: vec![0.0; num_params],
            v: vec![0.0; num_params],
            t: 0,
        }
    }

    /// Update parameters using AdamW
    pub fn step(
        &mut self,
        params: &mut [f32],
        grads: &[f32],
        lr: f32,
        beta1: f32,
        beta2: f32,
        weight_decay: f32,
        eps: f32,
    ) {
        self.t += 1;
        let t = self.t as f32;
        let bias_correction1 = 1.0 - beta1.powf(t);
        let bias_correction2 = 1.0 - beta2.powf(t);

        for i in 0..params.len() {
            // Weight decay
            let grad = grads[i] + weight_decay * params[i];

            // Update moments
            self.m[i] = beta1 * self.m[i] + (1.0 - beta1) * grad;
            self.v[i] = beta2 * self.v[i] + (1.0 - beta2) * grad * grad;

            // Bias correction
            let m_hat = self.m[i] / bias_correction1;
            let v_hat = self.v[i] / bias_correction2;

            // Update parameter
            params[i] -= lr * m_hat / (v_hat.sqrt() + eps);
        }
    }
}

/// LoRA fine-tuning engine
pub struct LoRAEngine {
    /// Model configuration
    pub config: ModelConfig,
    /// LoRA configuration
    pub lora_config: LoRAConfig,
    /// LoRA layers (one per transformer layer × 2: attention + FFN)
    pub layers: Vec<LoRALayer>,
    /// Optimizer state (flattened for all LoRA params)
    optimizer: AdamWState,
}

impl LoRAEngine {
    /// Create a new LoRA engine
    pub fn new(
        config: &ModelConfig,
        lora_config: &LoRAConfig,
        frozen_weights: &[TernaryMatrix],
    ) -> Self {
        let mut layers = Vec::new();

        // Create LoRA adapters for each frozen weight matrix
        for frozen in frozen_weights {
            let layer = LoRALayer::new(
                frozen.clone(),
                lora_config.rank,
                lora_config.alpha,
            );
            layers.push(layer);
        }

        // Count total trainable parameters
        let total_trainable: usize = layers
            .iter()
            .map(|l| l.adapter.num_params())
            .sum();

        let optimizer = AdamWState::new(total_trainable);

        Self {
            config: config.clone(),
            lora_config: lora_config.clone(),
            layers,
            optimizer,
        }
    }

    /// Forward pass through all LoRA layers
    pub fn forward(&self, input: &[f32], batch_size: usize) -> Vec<f32> {
        let hidden_dim = self.config.hidden_dim as usize;
        let mut current = input.to_vec();

        for layer in &self.layers {
            let mut output = vec![0.0f32; batch_size * hidden_dim];
            layer.forward(&current, &mut output, batch_size);
            current = output;
        }

        current
    }

    /// Get memory usage statistics
    pub fn memory_usage(&self) -> LoRAMemoryStats {
        let frozen_bytes: usize = self.layers
            .iter()
            .map(|l| l.frozen.packed_data().len())
            .sum();

        let trainable_bytes: usize = self.layers
            .iter()
            .map(|l| l.adapter.memory_usage())
            .sum();

        let optimizer_bytes = self.optimizer.m.len() * 8; // m + v

        LoRAMemoryStats {
            frozen_weights: frozen_bytes as u64,
            trainable_params: trainable_bytes as u64,
            optimizer_state: optimizer_bytes as u64,
        }
    }

    /// Flatten all trainable parameters into a single vector
    pub fn flatten_params(&self) -> Vec<f32> {
        let mut params = Vec::new();
        for layer in &self.layers {
            params.extend_from_slice(&layer.adapter.a);
            params.extend_from_slice(&layer.adapter.b);
        }
        params
    }

    /// Unflatten parameters back into LoRA adapters
    pub fn unflatten_params(&mut self, flat: &[f32]) {
        let mut offset = 0;
        for layer in &mut self.layers {
            let a_len = layer.adapter.in_dim * layer.adapter.rank;
            let b_len = layer.adapter.rank * layer.adapter.out_dim;

            layer.adapter.a.copy_from_slice(&flat[offset..offset + a_len]);
            offset += a_len;

            layer.adapter.b.copy_from_slice(&flat[offset..offset + b_len]);
            offset += b_len;
        }
    }
}

/// Memory usage statistics for LoRA
#[derive(Debug, Clone)]
pub struct LoRAMemoryStats {
    /// Frozen ternary weights (mmap'd)
    pub frozen_weights: u64,
    /// Trainable LoRA parameters (fp32)
    pub trainable_params: u64,
    /// AdamW optimizer state (fp32)
    pub optimizer_state: u64,
}

impl LoRAMemoryStats {
    /// Total memory usage
    pub fn total(&self) -> u64 {
        self.frozen_weights + self.trainable_params + self.optimizer_state
    }

    /// Human-readable summary
    pub fn summary(&self) -> String {
        format!(
            "LoRA Memory: {:.1}MB total (frozen: {:.1}MB, trainable: {:.1}MB, optimizer: {:.1}MB)",
            self.total() as f64 / (1024.0 * 1024.0),
            self.frozen_weights as f64 / (1024.0 * 1024.0),
            self.trainable_params as f64 / (1024.0 * 1024.0),
            self.optimizer_state as f64 / (1024.0 * 1024.0),
        )
    }
}

/// Training metrics for a single step
#[derive(Debug, Clone)]
pub struct TrainMetrics {
    /// Current loss
    pub loss: f32,
    /// Learning rate
    pub lr: f32,
    /// Gradient norm
    pub grad_norm: f32,
    /// Step number
    pub step: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::TernaryMatrix;

    #[test]
    fn test_lora_adapter_creation() {
        let adapter = LoRAAdapter::new(384, 384, 16, 32.0);
        assert_eq!(adapter.rank, 16);
        assert_eq!(adapter.in_dim, 384);
        assert_eq!(adapter.out_dim, 384);
        // A: 384*16 = 6144, B: 16*384 = 6144, total: 12288
        assert_eq!(adapter.num_params(), 12288);
    }

    #[test]
    fn test_lora_adapter_forward() {
        let mut adapter = LoRAAdapter::new(4, 4, 2, 4.0);
        // Set B to non-zero values (B is zero-initialized by design)
        adapter.b = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
        let input = vec![1.0, 2.0, 3.0, 4.0];
        let mut output = vec![0.0; 4];

        adapter.forward(&input, &mut output, 1);

        // Output should be non-zero
        assert!(output.iter().any(|&x| x.abs() > 1e-6));
    }

    #[test]
    fn test_lora_layer_forward() {
        let frozen = TernaryMatrix::quantize(&[1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 1.0], 3, 3).unwrap();
        let layer = LoRALayer::new(frozen, 2, 4.0);

        let input = vec![1.0, 0.0, -1.0];
        let mut output = vec![0.0; 3];

        layer.forward(&input, &mut output, 1);

        // Output should be non-zero
        assert!(output.iter().any(|&x| x.abs() > 1e-6));
    }

    #[test]
    fn test_adamw_step() {
        let mut params = vec![1.0, 2.0, 3.0];
        let grads = vec![0.1, 0.2, 0.3];
        let mut state = AdamWState::new(3);

        // Run more steps with larger learning rate
        for _ in 0..100 {
            state.step(&mut params, &grads, 0.01, 0.9, 0.999, 0.0, 1e-8);
        }

        // Parameters should have changed significantly
        assert!((params[0] - 1.0).abs() > 0.01);
        assert!((params[1] - 2.0).abs() > 0.01);
        assert!((params[2] - 3.0).abs() > 0.01);
    }

    #[test]
    fn test_lora_memory_stats() {
        let frozen = TernaryMatrix::quantize(&[1.0; 100], 10, 10).unwrap();
        let config = ModelConfig::default();
        let lora_config = LoRAConfig::default();

        let engine = LoRAEngine::new(&config, &lora_config, &[frozen]);
        let stats = engine.memory_usage();

        assert!(stats.frozen_weights > 0);
        assert!(stats.trainable_params > 0);
        assert!(stats.optimizer_state > 0);
        assert_eq!(stats.total(), stats.frozen_weights + stats.trainable_params + stats.optimizer_state);
    }

    #[test]
    fn test_flatten_unflatten_params() {
        let frozen = TernaryMatrix::quantize(&[1.0; 100], 10, 10).unwrap();
        let config = ModelConfig::default();
        let lora_config = LoRAConfig::default();

        let mut engine = LoRAEngine::new(&config, &lora_config, &[frozen]);

        let flat = engine.flatten_params();
        let original_a = engine.layers[0].adapter.a.clone();
        let original_b = engine.layers[0].adapter.b.clone();

        // Modify params
        engine.layers[0].adapter.a[0] = 999.0;

        // Unflatten
        engine.unflatten_params(&flat);

        // Should be restored
        assert_eq!(engine.layers[0].adapter.a, original_a);
        assert_eq!(engine.layers[0].adapter.b, original_b);
    }
}

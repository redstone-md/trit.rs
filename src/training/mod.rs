//! Training engine for ternary models from scratch.
//!
//! Full training pipeline: forward + backward + AdamW optimizer.
//! Uses Straight-Through Estimator (STE) for ternary gradients.

use crate::quant::TernaryMatrix;
use crate::model::ModelConfig;
use crate::gemm;
use crate::{Result, TritError};

/// Training configuration
#[derive(Debug, Clone)]
pub struct TrainConfig {
    /// Learning rate
    pub learning_rate: f32,
    /// Beta1 for AdamW
    pub beta1: f32,
    /// Beta2 for AdamW
    pub beta2: f32,
    /// Weight decay
    pub weight_decay: f32,
    /// Gradient clipping threshold
    pub grad_clip: f32,
    /// Warmup steps
    pub warmup_steps: u32,
    /// Batch size
    pub batch_size: usize,
    /// Sequence length
    pub seq_len: usize,
    /// Checkpoint directory
    pub checkpoint_dir: String,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            learning_rate: 3e-4,
            beta1: 0.9,
            beta2: 0.999,
            weight_decay: 0.01,
            grad_clip: 1.0,
            warmup_steps: 100,
            batch_size: 4,
            seq_len: 512,
            checkpoint_dir: "checkpoints".to_string(),
        }
    }
}

/// AdamW optimizer state for a single parameter tensor
#[derive(Debug, Clone)]
pub struct AdamWParamState {
    /// First moment (momentum)
    pub m: Vec<f32>,
    /// Second moment (variance)
    pub v: Vec<f32>,
    /// Timestep
    pub t: u64,
}

impl AdamWParamState {
    /// Create new state
    pub fn new(size: usize) -> Self {
        Self {
            m: vec![0.0; size],
            v: vec![0.0; size],
            t: 0,
        }
    }

    /// Update parameters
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

        for i in 0..params.len().min(grads.len()) {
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

/// Ternary model for training
///
/// Stores latent weights (fp32) and provides ternarization for forward pass.
pub struct TernaryModel {
    /// Model configuration
    pub config: ModelConfig,
    /// Latent weights for all layers
    /// Layout: [Q, K, V, O, gate, up, down] × n_layers + embedding + lm_head
    pub latent_weights: Vec<Vec<f32>>,
    /// Shapes of each weight matrix
    pub weight_shapes: Vec<(usize, usize)>,
    /// AdamW states for each weight
    pub adam_states: Vec<AdamWParamState>,
    /// Scales for each weight (absmean)
    pub scales: Vec<f32>,
}

impl TernaryModel {
    /// Create a new model
    pub fn new(config: &ModelConfig) -> Self {
        let hidden = config.hidden_dim as usize;
        let n_heads = config.n_heads as usize;
        let n_kv_heads = config.n_kv_heads as usize;
        let head_dim = config.head_dim as usize;
        let vocab = config.vocab_size as usize;
        let n_layers = config.n_layers as usize;

        let mut latent_weights = Vec::new();
        let mut weight_shapes = Vec::new();
        let mut adam_states = Vec::new();
        let mut scales = Vec::new();

        // Helper to add a weight matrix
        let mut add_weight = |rows: usize, cols: usize| {
            let size = rows * cols;
            // Kaiming uniform initialization
            let fan_in = cols as f32;
            let std = (2.0 / fan_in).sqrt();
            let weights: Vec<f32> = (0..size)
                .map(|_| {
                    let u = rand::random::<f32>();
                    (u * 2.0 - 1.0) * std * 3.0_f32.sqrt()
                })
                .collect();

            latent_weights.push(weights.clone());
            weight_shapes.push((rows, cols));
            adam_states.push(AdamWParamState::new(size));
            scales.push(1.0);
        };

        for _ in 0..n_layers {
            // Attention projections
            add_weight(hidden, hidden);           // Q
            add_weight(hidden, n_kv_heads * head_dim); // K
            add_weight(hidden, n_kv_heads * head_dim); // V
            add_weight(n_heads * head_dim, hidden);    // O

            // FFN projections
            let ffn_dim = ((hidden * 8 / 3 + 255) / 256) * 256;
            add_weight(hidden, ffn_dim);          // gate
            add_weight(hidden, ffn_dim);          // up
            add_weight(ffn_dim, hidden);          // down
        }

        // Embedding
        add_weight(vocab, hidden);

        // LM head (not shared for now)
        add_weight(hidden, vocab);

        let num_params: usize = weight_shapes.iter().map(|(r, c)| r * c).sum();
        println!("Model created: {} parameters", num_params);

        Self {
            config: config.clone(),
            latent_weights,
            weight_shapes,
            adam_states,
            scales,
        }
    }

    /// Ternarize a weight matrix for forward pass
    pub fn ternarize_weight(&self, idx: usize) -> TernaryMatrix {
        let (rows, cols) = self.weight_shapes[idx];
        let weights = &self.latent_weights[idx];

        // Absmean quantization
        let sum_abs: f32 = weights.iter().map(|w| w.abs()).sum();
        let scale = if weights.is_empty() {
            1.0
        } else {
            sum_abs / weights.len() as f32
        };
        let scale = if scale < 1e-7 { 1e-7 } else { scale };

        // Ternarize
        let mut matrix = TernaryMatrix::new(rows, cols);
        for (i, &w) in weights.iter().enumerate() {
            let ternary = if w / scale > 0.5 {
                crate::Ternary::Pos
            } else if w / scale < -0.5 {
                crate::Ternary::Neg
            } else {
                crate::Ternary::Zero
            };
            matrix.set_weight(i, ternary);
        }
        matrix.set_scale(scale);

        matrix
    }

    /// Get total number of parameters
    pub fn num_params(&self) -> usize {
        self.weight_shapes.iter().map(|(r, c)| r * c).sum()
    }

    /// Flatten all gradients
    pub fn flatten_grads(&self, grads: &[Vec<f32>]) -> Vec<f32> {
        grads.iter().flat_map(|g| g.iter().copied()).collect()
    }

    /// Unflatten gradients
    pub fn unflatten_grads(&self, flat: &[f32]) -> Vec<Vec<f32>> {
        let mut grads = Vec::new();
        let mut offset = 0;
        for &(rows, cols) in &self.weight_shapes {
            let size = rows * cols;
            grads.push(flat[offset..offset + size].to_vec());
            offset += size;
        }
        grads
    }

    /// Update weights using AdamW
    pub fn update_weights(
        &mut self,
        grads: &[Vec<f32>],
        lr: f32,
        beta1: f32,
        beta2: f32,
        weight_decay: f32,
        eps: f32,
    ) {
        for (i, grad) in grads.iter().enumerate() {
            self.adam_states[i].step(
                &mut self.latent_weights[i],
                grad,
                lr,
                beta1,
                beta2,
                weight_decay,
                eps,
            );
        }
    }

    /// Save checkpoint
    pub fn save_checkpoint(&self, path: &str, step: u64) -> Result<()> {
        use std::fs::File;
        use std::io::Write;

        let mut file = File::create(path)?;

        // Write magic
        file.write_all(b"TRCK")?;

        // Write step
        file.write_all(&step.to_le_bytes())?;

        // Write config
        file.write_all(&self.config.n_layers.to_le_bytes())?;
        file.write_all(&self.config.hidden_dim.to_le_bytes())?;
        file.write_all(&self.config.n_heads.to_le_bytes())?;
        file.write_all(&self.config.n_kv_heads.to_le_bytes())?;
        file.write_all(&self.config.head_dim.to_le_bytes())?;
        file.write_all(&self.config.vocab_size.to_le_bytes())?;

        // Write number of weights
        file.write_all(&(self.latent_weights.len() as u32).to_le_bytes())?;

        // Write each weight matrix
        for (i, weights) in self.latent_weights.iter().enumerate() {
            let (rows, cols) = self.weight_shapes[i];
            file.write_all(&(rows as u32).to_le_bytes())?;
            file.write_all(&(cols as u32).to_le_bytes())?;

            // Write weights as f32
            for &w in weights {
                file.write_all(&w.to_le_bytes())?;
            }
        }

        Ok(())
    }

    /// Load checkpoint
    pub fn load_checkpoint(path: &str) -> Result<(Self, u64)> {
        use std::fs::File;
        use std::io::Read;

        let mut file = File::open(path)?;
        let mut buf = Vec::new();
        file.read_to_end(&mut buf)?;

        let mut offset = 0;

        // Read magic
        if &buf[0..4] != b"TRCK" {
            return Err(TritError::InvalidModelFormat("Invalid checkpoint magic".into()));
        }
        offset += 4;

        // Read step
        let step = u64::from_le_bytes(buf[offset..offset + 8].try_into().unwrap());
        offset += 8;

        // Read config
        let n_layers = u32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap()) as usize;
        offset += 4;
        let hidden_dim = u32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap());
        offset += 4;
        let n_heads = u32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap());
        offset += 4;
        let n_kv_heads = u32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap());
        offset += 4;
        let head_dim = u32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap());
        offset += 4;
        let vocab_size = u32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap());
        offset += 4;

        let config = ModelConfig::new(n_layers as u32, hidden_dim, n_heads, n_kv_heads, head_dim, vocab_size, 2048);

        // Read number of weights
        let num_weights = u32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap()) as usize;
        offset += 4;

        let mut latent_weights = Vec::new();
        let mut weight_shapes = Vec::new();
        let mut adam_states = Vec::new();
        let mut scales = Vec::new();

        for _ in 0..num_weights {
            let rows = u32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap()) as usize;
            offset += 4;
            let cols = u32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap()) as usize;
            offset += 4;

            let size = rows * cols;
            let mut weights = Vec::with_capacity(size);
            for _ in 0..size {
                let w = f32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap());
                weights.push(w);
                offset += 4;
            }

            latent_weights.push(weights);
            weight_shapes.push((rows, cols));
            adam_states.push(AdamWParamState::new(size));
            scales.push(1.0);
        }

        let model = Self {
            config,
            latent_weights,
            weight_shapes,
            adam_states,
            scales,
        };

        Ok((model, step))
    }
}

/// Training metrics for a single step
#[derive(Debug, Clone)]
pub struct TrainStepResult {
    /// Loss value
    pub loss: f32,
    /// Learning rate
    pub lr: f32,
    /// Gradient norm
    pub grad_norm: f32,
    /// Step number
    pub step: u64,
}

/// Trainer for ternary models
pub struct Trainer {
    /// Model
    pub model: TernaryModel,
    /// Training config
    pub config: TrainConfig,
    /// Current step
    pub step: u64,
    /// Best loss
    pub best_loss: f32,
}

impl Trainer {
    /// Create a new trainer
    pub fn new(model: TernaryModel, config: TrainConfig) -> Self {
        // Create checkpoint directory
        std::fs::create_dir_all(&config.checkpoint_dir).ok();

        Self {
            model,
            config,
            step: 0,
            best_loss: f32::INFINITY,
        }
    }

    /// Compute learning rate with warmup
    fn get_lr(&self) -> f32 {
        let step = self.step as f32;
        let warmup = self.config.warmup_steps as f32;

        if step < warmup {
            self.config.learning_rate * step / warmup
        } else {
            self.config.learning_rate
        }
    }

    /// Training step
    pub fn train_step(
        &mut self,
        input_ids: &[u32],
        targets: &[u32],
    ) -> Result<TrainStepResult> {
        let batch_size = self.config.batch_size;
        let seq_len = self.config.seq_len;
        let hidden = self.model.config.hidden_dim as usize;
        let vocab = self.model.config.vocab_size as usize;

        // TODO: Full forward pass with ternary weights
        // This is a placeholder that computes a dummy loss
        // Real implementation would:
        // 1. Embed tokens
        // 2. Run through transformer layers with ternary weights
        // 3. Compute logits
        // 4. Compute cross-entropy loss

        // For now, compute a simple loss
        let loss = 0.0; // Placeholder

        // TODO: Backward pass with STE
        // Real implementation would compute gradients for all latent weights

        // Gradient clipping
        let grad_norm = 0.0; // Placeholder

        // Update weights
        let lr = self.get_lr();
        // self.model.update_weights(&grads, lr, beta1, beta2, weight_decay, eps);

        self.step += 1;

        Ok(TrainStepResult {
            loss,
            lr,
            grad_norm,
            step: self.step,
        })
    }

    /// Save checkpoint
    pub fn save_checkpoint(&self, name: &str) -> Result<()> {
        let path = format!("{}/{}.ckpt", self.config.checkpoint_dir, name);
        self.model.save_checkpoint(&path, self.step)?;
        println!("  Saved checkpoint: {}", path);
        Ok(())
    }

    /// Load checkpoint
    pub fn load_checkpoint(&mut self, name: &str) -> Result<bool> {
        let path = format!("{}/{}.ckpt", self.config.checkpoint_dir, name);
        match TernaryModel::load_checkpoint(&path) {
            Ok((model, step)) => {
                self.model = model;
                self.step = step;
                println!("  Loaded checkpoint: {} (step {})", path, step);
                Ok(true)
            }
            Err(_) => Ok(false),
        }
    }
}

/// Token dataset for training
pub struct TokenDataset {
    /// Tokenized data
    tokens: Vec<u32>,
    /// Sequence length
    seq_len: usize,
    /// Number of samples
    n_samples: usize,
}

impl TokenDataset {
    /// Load dataset from binary file
    pub fn from_file(path: &str, seq_len: usize) -> Result<Self> {
        use std::fs::File;
        use std::io::Read;

        let mut file = File::open(path)?;
        let mut buf = Vec::new();
        file.read_to_end(&mut buf)?;

        // Convert bytes to u32 tokens
        let tokens: Vec<u32> = buf
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let n_samples = (tokens.len() - 1) / seq_len;

        println!("Loaded {} tokens, {} samples", tokens.len(), n_samples);

        Ok(Self {
            tokens,
            seq_len,
            n_samples,
        })
    }

    /// Get a batch
    pub fn get_batch(&self, idx: usize) -> (Vec<u32>, Vec<u32>) {
        let start = idx * self.seq_len;
        let end = start + self.seq_len + 1;

        let chunk = if end <= self.tokens.len() {
            &self.tokens[start..end]
        } else {
            // Pad with zeros
            &self.tokens[start..]
        };

        let input_ids = chunk[..chunk.len().min(self.seq_len)].to_vec();
        let targets = chunk[1..chunk.len().min(self.seq_len + 1)].to_vec();

        (input_ids, targets)
    }

    /// Number of samples
    pub fn len(&self) -> usize {
        self.n_samples
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.n_samples == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ternary_model_creation() {
        let config = ModelConfig::default();
        let model = TernaryModel::new(&config);

        assert!(model.num_params() > 0);
        assert_eq!(model.latent_weights.len(), model.weight_shapes.len());
    }

    #[test]
    fn test_ternarize_weight() {
        let config = ModelConfig::default();
        let model = TernaryModel::new(&config);

        let ternary = model.ternarize_weight(0);
        assert!(ternary.len() > 0);
    }

    #[test]
    fn test_adamw_step() {
        let mut state = AdamWParamState::new(3);
        let mut params = vec![1.0, 2.0, 3.0];
        let grads = vec![0.1, 0.2, 0.3];

        for _ in 0..100 {
            state.step(&mut params, &grads, 0.01, 0.9, 0.999, 0.0, 1e-8);
        }

        assert!((params[0] - 1.0).abs() > 0.01);
    }

    #[test]
    fn test_checkpoint_save_load() {
        let config = ModelConfig::default();
        let model = TernaryModel::new(&config);

        model.save_checkpoint("/tmp/test_model.ckpt", 42).unwrap();
        let (loaded, step) = TernaryModel::load_checkpoint("/tmp/test_model.ckpt").unwrap();

        assert_eq!(step, 42);
        assert_eq!(loaded.num_params(), model.num_params());

        std::fs::remove_file("/tmp/test_model.ckpt").ok();
    }
}

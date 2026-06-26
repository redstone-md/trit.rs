//! Training engine for ternary models from scratch.
//!
//! Full training pipeline: forward + backward + AdamW optimizer.
//! Uses Straight-Through Estimator (STE) for ternary gradients.

pub mod helpers;
pub mod forward;
pub mod backward;

use crate::model::ModelConfig;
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
            let grad = grads[i] + weight_decay * params[i];
            self.m[i] = beta1 * self.m[i] + (1.0 - beta1) * grad;
            self.v[i] = beta2 * self.v[i] + (1.0 - beta2) * grad * grad;
            let m_hat = self.m[i] / bias_correction1;
            let v_hat = self.v[i] / bias_correction2;
            params[i] -= lr * m_hat / (v_hat.sqrt() + eps);
        }
    }
}

/// Ternary model for training.
///
/// Stores latent weights (fp32) and provides ternarization for forward pass.
/// Includes separate norm weights (fp32, not ternarized).
pub struct TernaryModel {
    /// Model configuration
    pub config: ModelConfig,
    /// Latent weights for ternary layers.
    /// Layout per layer: [Q, K, V, O, gate, up, down]
    /// Then: [embedding, lm_head]
    pub latent_weights: Vec<Vec<f32>>,
    /// Shapes of each ternary weight matrix
    pub weight_shapes: Vec<(usize, usize)>,
    /// AdamW states for ternary weights
    pub adam_states: Vec<AdamWParamState>,
    /// Scales for each ternary weight (absmean)
    pub scales: Vec<f32>,
    /// RMSNorm weights (fp32, not ternarized).
    /// Layout: [norm1_layer0, norm2_layer0, norm1_layer1, norm2_layer1, ..., final_norm]
    pub norm_weights: Vec<Vec<f32>>,
    /// AdamW states for norm weights
    pub norm_adam_states: Vec<AdamWParamState>,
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

        let attn_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let ffn_dim = ((hidden * 8 / 3 + 255) / 256) * 256;

        let mut latent_weights = Vec::new();
        let mut weight_shapes = Vec::new();
        let mut adam_states = Vec::new();
        let mut scales = Vec::new();

        // Helper to add a weight matrix (Kaiming init)
        let mut add_weight = |rows: usize, cols: usize| {
            let size = rows * cols;
            let fan_in = cols as f32;
            let std = (2.0 / fan_in).sqrt();
            let weights: Vec<f32> = (0..size)
                .map(|_| {
                    let u = rand::random::<f32>();
                    (u * 2.0 - 1.0) * std * 3.0_f32.sqrt()
                })
                .collect();

            latent_weights.push(weights);
            weight_shapes.push((rows, cols));
            adam_states.push(AdamWParamState::new(size));
            scales.push(1.0);
        };

        // Ternary weights: 7 per layer
        for _ in 0..n_layers {
            add_weight(hidden, hidden);           // Q
            add_weight(hidden, kv_dim);           // K
            add_weight(hidden, kv_dim);           // V
            add_weight(attn_dim, hidden);         // O
            add_weight(hidden, ffn_dim);          // gate
            add_weight(hidden, ffn_dim);          // up
            add_weight(ffn_dim, hidden);          // down
        }

        // Embedding and LM head
        add_weight(vocab, hidden);  // embedding (index = 7*n_layers)
        add_weight(hidden, vocab);  // lm head  (index = 7*n_layers + 1)

        let num_params: usize = weight_shapes.iter().map(|(r, c)| r * c).sum();

        // ── RMSNorm weights (fp32, init to 1.0) ────────────────────
        let mut norm_weights = Vec::new();
        let mut norm_adam_states = Vec::new();

        // 2 norms per layer + 1 final norm
        for _ in 0..(2 * n_layers + 1) {
            let w = vec![1.0f32; hidden];
            norm_weights.push(w);
            norm_adam_states.push(AdamWParamState::new(hidden));
        }

        let norm_params = (2 * n_layers + 1) * hidden;
        println!(
            "Model created: {} ternary params + {} norm params = {} total",
            num_params,
            norm_params,
            num_params + norm_params
        );

        Self {
            config: config.clone(),
            latent_weights,
            weight_shapes,
            adam_states,
            scales,
            norm_weights,
            norm_adam_states,
        }
    }

    /// Get total number of ternary parameters
    pub fn num_params(&self) -> usize {
        self.weight_shapes.iter().map(|(r, c)| r * c).sum()
    }

    /// Update weights using AdamW from computed gradients.
    pub fn update_weights(
        &mut self,
        grads: &backward::GradState,
        lr: f32,
        beta1: f32,
        beta2: f32,
        weight_decay: f32,
        eps: f32,
    ) {
        // Update ternary weights
        for (i, grad) in grads.layer_grads.iter().enumerate() {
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
        // Embedding
        self.adam_states[7 * self.config.n_layers as usize].step(
            &mut self.latent_weights[7 * self.config.n_layers as usize],
            &grads.demb,
            lr, beta1, beta2, weight_decay, eps,
        );
        // LM head
        self.adam_states[7 * self.config.n_layers as usize + 1].step(
            &mut self.latent_weights[7 * self.config.n_layers as usize + 1],
            &grads.dlm_head,
            lr, beta1, beta2, weight_decay, eps,
        );

        // Update norm weights
        for (i, grad) in grads.norm_grads.iter().enumerate() {
            self.norm_adam_states[i].step(
                &mut self.norm_weights[i],
                grad,
                lr,
                beta1,
                beta2,
                weight_decay,
                eps,
            );
        }
        self.norm_adam_states[2 * self.config.n_layers as usize].step(
            &mut self.norm_weights[2 * self.config.n_layers as usize],
            &grads.dfinal_norm,
            lr, beta1, beta2, weight_decay, eps,
        );
    }

    /// Save checkpoint
    pub fn save_checkpoint(&self, path: &str, step: u64) -> Result<()> {
        use std::fs::File;
        use std::io::Write;

        let mut file = File::create(path)?;

        file.write_all(b"TRCK")?;
        file.write_all(&step.to_le_bytes())?;

        // Config
        file.write_all(&self.config.n_layers.to_le_bytes())?;
        file.write_all(&self.config.hidden_dim.to_le_bytes())?;
        file.write_all(&self.config.n_heads.to_le_bytes())?;
        file.write_all(&self.config.n_kv_heads.to_le_bytes())?;
        file.write_all(&self.config.head_dim.to_le_bytes())?;
        file.write_all(&self.config.vocab_size.to_le_bytes())?;

        // Ternary weights
        file.write_all(&(self.latent_weights.len() as u32).to_le_bytes())?;
        for (i, weights) in self.latent_weights.iter().enumerate() {
            let (rows, cols) = self.weight_shapes[i];
            file.write_all(&(rows as u32).to_le_bytes())?;
            file.write_all(&(cols as u32).to_le_bytes())?;
            for &w in weights {
                file.write_all(&w.to_le_bytes())?;
            }
        }

        // Norm weights
        file.write_all(&(self.norm_weights.len() as u32).to_le_bytes())?;
        for weights in &self.norm_weights {
            file.write_all(&(weights.len() as u32).to_le_bytes())?;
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

        if &buf[0..4] != b"TRCK" {
            return Err(TritError::InvalidModelFormat("Invalid checkpoint magic".into()));
        }
        offset += 4;

        let step = u64::from_le_bytes(buf[offset..offset + 8].try_into().unwrap());
        offset += 8;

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

        // Ternary weights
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

        // Norm weights
        let num_norms = u32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap()) as usize;
        offset += 4;
        let mut norm_weights = Vec::new();
        let mut norm_adam_states = Vec::new();

        for _ in 0..num_norms {
            let size = u32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap()) as usize;
            offset += 4;
            let mut weights = Vec::with_capacity(size);
            for _ in 0..size {
                let w = f32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap());
                weights.push(w);
                offset += 4;
            }
            norm_weights.push(weights);
            norm_adam_states.push(AdamWParamState::new(size));
        }

        let model = Self {
            config,
            latent_weights,
            weight_shapes,
            adam_states,
            scales,
            norm_weights,
            norm_adam_states,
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

    /// Training step — full forward + backward + weight update.
    pub fn train_step(
        &mut self,
        input_ids: &[u32],
        targets: &[u32],
    ) -> Result<TrainStepResult> {
        let eps = 1e-8f32;

        // ── Forward pass ────────────────────────────────────────────
        let state = forward::forward(
            &self.model.config,
            &self.model.latent_weights,
            &self.model.norm_weights,
            input_ids,
            targets,
        );

        let loss = state.loss;

        // ── Backward pass ───────────────────────────────────────────
        let grads = backward::backward(
            &self.model.config,
            &state,
            &self.model.latent_weights,
            &self.model.norm_weights,
            targets,
        );

        // ── Gradient clipping ───────────────────────────────────────
        let mut total_sq = 0.0f32;
        for g in &grads.layer_grads {
            total_sq += g.iter().map(|x| x * x).sum::<f32>();
        }
        for g in &grads.norm_grads {
            total_sq += g.iter().map(|x| x * x).sum::<f32>();
        }
        total_sq += grads.demb.iter().map(|x| x * x).sum::<f32>();
        total_sq += grads.dlm_head.iter().map(|x| x * x).sum::<f32>();
        total_sq += grads.dfinal_norm.iter().map(|x| x * x).sum::<f32>();
        let grad_norm = total_sq.sqrt();

        let lr = self.get_lr();

        // ── Weight update ───────────────────────────────────────────
        if grad_norm > 0.0 {
            self.model.update_weights(
                &grads,
                lr,
                self.config.beta1,
                self.config.beta2,
                self.config.weight_decay,
                eps,
            );
        }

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

    /// Get a batch (input_ids, targets) — each of length seq_len
    pub fn get_batch(&self, idx: usize) -> (Vec<u32>, Vec<u32>) {
        let start = idx * self.seq_len;
        let end = (start + self.seq_len + 1).min(self.tokens.len());

        let chunk = &self.tokens[start..end];
        let len = chunk.len().min(self.seq_len);

        let input_ids = chunk[..len].to_vec();
        let targets = chunk[1..len + 1].to_vec();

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
        // 6 layers * 7 weights + emb + lm_head = 44 ternary weight matrices
        assert_eq!(model.latent_weights.len(), 44);
        // 6 layers * 2 norms + 1 final = 13 norm weight vectors
        assert_eq!(model.norm_weights.len(), 13);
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
        assert_eq!(loaded.norm_weights.len(), model.norm_weights.len());

        std::fs::remove_file("/tmp/test_model.ckpt").ok();
    }
}

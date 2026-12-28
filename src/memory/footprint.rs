//! The memory a training step needs.

use super::format_bytes;
use crate::dtype::F32_BYTES;
use crate::models::{ActivationKind, Transformer, TransformerConfig};
use crate::nn::names::LORA_B;
use crate::nn::{LoraConfig, Module};

/// Bytes of the weights of `module` in memory: its buffers (packed or
/// 16-bit tensors) as stored, its parameters as `f32`.
pub fn module_bytes(module: &dyn Module) -> u64 {
    let frozen: usize = module.named_buffers().iter().map(|(_, b)| b.bytes()).sum();
    (frozen + module.named_parameters().iter().map(|(_, t)| t.numel() * F32_BYTES).sum::<usize>()) as u64
}

/// Shape of one training micro-batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrainingShape {
    pub batch: usize,
    pub seq: usize,
}

/// The weights of a model being trained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainingWeights {
    /// Latent `f32` weights, whose ternary projections are fake-quantised
    /// into a copy in every forward pass (training from scratch, or a base
    /// loaded with latent weights).
    Latent,
    /// A frozen packed base, as LoRA on a `.trit` or GGUF model, of
    /// `resident` bytes in memory ([`module_bytes`]).
    Packed { resident: u64 },
}

impl TrainingWeights {
    /// The weights of `model`: packed when it holds buffers.
    pub fn of(model: &Transformer) -> Self {
        if model.named_buffers().is_empty() {
            Self::Latent
        } else {
            Self::Packed { resident: module_bytes(model) }
        }
    }
}

/// Peak memory of one training step of [`crate::models::Transformer`].
///
/// The terms follow the autograd graph of this crate (all buffers `f32`):
/// the forward graph — including the fake-quantised copy of every latent
/// ternary weight and the attention probabilities — stays alive until the
/// backward pass, which in turn holds per-op gradient temporaries. The model
/// was checked against allocator measurements of real steps, and against the
/// peak resident memory of LoRA fine-tunes of Bonsai 1.7B, which it bounds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TrainingFootprint {
    /// Model weights (latent `f32`, or the resident bytes of a packed base).
    pub weights: u64,
    /// The part of `weights` that a loaded model holds in memory of its own,
    /// which a [`MemoryBudget`](super::MemoryBudget) read after the load no
    /// longer counts as available. Weights mapped from a file are not among
    /// them: their pages count as available, though a step needs them.
    pub loaded: u64,
    /// Optimiser state of the trainable parameters.
    pub optimizer: u64,
    /// Tensors saved by the forward graph.
    pub activations: u64,
    /// Largest set of simultaneously live backward temporaries and gradients.
    pub backward: u64,
}

impl TrainingFootprint {
    /// Estimate the footprint of training `cfg` on micro-batches of `shape`.
    ///
    /// * `trainable` — number of parameters that receive gradients;
    /// * `weights` — latent weights, or a frozen packed base;
    /// * `optimizer_slots` — state buffers per trainable parameter (AdamW: 2).
    ///
    /// With LoRA adapters (`cfg.lora`) only the adapters train, so the
    /// embedding table gets no gradient.
    pub fn estimate(
        cfg: &TransformerConfig,
        shape: TrainingShape,
        trainable: usize,
        weights: TrainingWeights,
        optimizer_slots: usize,
    ) -> Self {
        let (b, t) = (shape.batch, shape.seq);
        let m = b * t;
        let (h, q, kv, f, v, l) = (cfg.hidden_size, cfg.q_dim(), cfg.kv_dim(), cfg.intermediate_size, cfg.vocab_size, cfg.num_layers);
        let attention_probs = b * cfg.num_heads * t * t;

        let (weight_bytes, ste_copies) = match weights {
            TrainingWeights::Latent => ((cfg.num_params() * F32_BYTES) as u64, cfg.ternary_params()),
            TrainingWeights::Packed { resident } => (resident, 0),
        };

        let mut per_layer = m * (11 * h + 4 * q + 3 * kv + 5 * f + 2) + attention_probs;
        if !cfg.quantize_activations {
            per_layer -= m * (5 * h + q + f);
        }
        if cfg.sub_norms {
            per_layer += m * (q + f + 2);
        }
        // One elementwise step more than SiLU.
        if cfg.activation == ActivationKind::Relu2 {
            per_layer += m * f;
        }
        if cfg.dropout > 0.0 {
            per_layer += 4 * m * h;
        }
        // Layers below the first adapted one record no graph: they save nothing.
        let graph_layers = l - cfg.lora.as_ref().map_or(0, LoraConfig::first_layer).min(l);
        let activations = ste_copies + graph_layers * per_layer + m * (2 * h + 1) + m * v;

        let embedding_grad = if cfg.lora.is_some() { 0 } else { v * h };
        let backward = [
            2 * m * v + m * h + embedding_grad,
            trainable + embedding_grad + m * h,
            trainable + m * h + attention_probs + 2 * m * (q + kv),
        ]
        .into_iter()
        .max()
        .unwrap_or(0);

        let floats = |n: usize| (n * F32_BYTES) as u64;
        Self {
            weights: weight_bytes,
            loaded: 0,
            optimizer: floats(optimizer_slots * trainable),
            activations: floats(activations),
            backward: floats(backward),
        }
    }

    /// [`TrainingFootprint::estimate`] for `model` as it is loaded, its
    /// `trainable` parameters with `optimizer_slots` state buffers each,
    /// and the activations of its trainable LoRA adapters: every adapted
    /// projection keeps its base output, the update, the scaled update and
    /// their sum (three outputs more than unadapted), and the rank-wide
    /// product of its input. `trainable` may exceed the model's own count
    /// for adapters of a rank that many times higher, which are checked on
    /// adapters of rank 1 before they are allocated: their weights are
    /// counted, but not as loaded.
    pub fn for_model(model: &Transformer, shape: TrainingShape, trainable: usize, optimizer_slots: usize) -> Self {
        let mut footprint = Self::estimate(model.config(), shape, trainable, TrainingWeights::of(model), optimizer_slots);
        let rank_scale = trainable.div_ceil(model.num_trainable_parameters().max(1)).max(1);
        let per_token: usize = model
            .trainable_parameters()
            .iter()
            .filter(|(name, _)| name.rsplit('.').next() == Some(LORA_B))
            .map(|(_, b)| 3 * b.size(0) + rank_scale * b.size(1))
            .sum();
        let built = module_bytes(model);
        let mapped: usize = model.named_buffers().iter().map(|(_, b)| b.mapped_bytes()).sum();
        let unbuilt = trainable.saturating_sub(model.num_trainable_parameters()) * F32_BYTES;
        footprint.weights = built + unbuilt as u64;
        footprint.loaded = built - mapped as u64;
        footprint.activations += (shape.batch * shape.seq * per_token * F32_BYTES) as u64;
        footprint
    }

    pub fn total(&self) -> u64 {
        self.weights + self.optimizer + self.activations + self.backward
    }

    /// What a budget read after the model loaded must still hold: all but
    /// the weights loaded into memory of their own.
    pub fn beyond_loaded(&self) -> u64 {
        self.total() - self.loaded
    }

    pub fn summary(&self) -> String {
        format!(
            "{} (weights {}, optimizer {}, activations {}, backward {})",
            format_bytes(self.total()),
            format_bytes(self.weights),
            format_bytes(self.optimizer),
            format_bytes(self.activations),
            format_bytes(self.backward)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{export_trit, load_model, ExportOptions, LoadOptions};
    use crate::testing::TempDir;

    #[test]
    fn training_footprint_grows_with_model_and_batch() {
        let cfg = TransformerConfig::new(1000, 128, 4, 4, 2, 256);
        let small = TrainingShape { batch: 1, seq: 64 };
        let big = TrainingShape { batch: 4, seq: 256 };
        let n = cfg.num_params();
        let a = TrainingFootprint::estimate(&cfg, small, n, TrainingWeights::Latent, 2);
        let b = TrainingFootprint::estimate(&cfg, big, n, TrainingWeights::Latent, 2);
        assert!(b.total() > a.total());
        assert_eq!(a.optimizer, (2 * n * F32_BYTES) as u64);
        // Persistent state alone is at least 16 bytes per parameter.
        assert!(a.total() >= (n * 16) as u64);
        // Of a model not loaded yet, all is still needed.
        assert_eq!(a.beyond_loaded(), a.total());
        let lora = TrainingFootprint::estimate(&cfg, small, n / 100, TrainingWeights::Packed { resident: 1 << 20 }, 2);
        assert!(lora.weights < a.weights && lora.total() < a.total());
    }

    #[test]
    fn adapters_on_upper_layers_save_only_their_activations() {
        let mut cfg = TransformerConfig::new(1000, 128, 4, 4, 2, 256);
        let shape = TrainingShape { batch: 2, seq: 64 };
        let mut estimate = |layers: Option<&str>| {
            cfg.lora = Some(LoraConfig { layers: layers.map(|l| l.parse().unwrap()), ..LoraConfig::default() });
            TrainingFootprint::estimate(&cfg, shape, 1000, TrainingWeights::Packed { resident: 0 }, 2)
        };
        let (all, upper, top) = (estimate(None), estimate(Some("2..")), estimate(Some("3..")));
        assert_eq!(estimate(Some("0..")), all);
        // Activations fall by the same amount for every layer left out.
        let (two, three) = (all.activations - upper.activations, all.activations - top.activations);
        assert!(two > 0 && 3 * two == 2 * three);
        assert_eq!((upper.weights, upper.optimizer, upper.backward), (all.weights, all.optimizer, all.backward));
    }

    /// The footprint of LoRA on a packed model, term by term: the weights as
    /// they are resident, no fake-quantised copies and no gradient of the
    /// frozen embedding table.
    #[test]
    fn packed_lora_footprint_is_the_sum_of_its_parts() {
        let dir = TempDir::new("footprint-packed");
        let path = dir.file("m.trit");
        let mut cfg = TransformerConfig::new(500, 64, 2, 4, 2, 64);
        cfg.intermediate_size = 96;
        export_trit(&path, &Transformer::new(cfg).unwrap(), None, &ExportOptions::default()).unwrap();
        let lora = LoraConfig { rank: 2, ..LoraConfig::default() };
        let model = load_model(&path, &LoadOptions { lora: Some(lora), ..Default::default() }).unwrap().model;
        model.freeze_except(&LoraConfig::is_adapter_param);
        let n = model.num_trainable_parameters();
        let shape = TrainingShape { batch: 2, seq: 16 };
        let f = TrainingFootprint::for_model(&model, shape, n, 2);

        let c = model.config();
        let resident: usize = model.named_buffers().iter().map(|(_, b)| b.bytes()).sum::<usize>()
            + model.named_parameters().iter().map(|(_, t)| t.numel() * F32_BYTES).sum::<usize>();
        assert_eq!(TrainingWeights::of(&model), TrainingWeights::Packed { resident: resident as u64 });
        assert!(f.weights == resident as u64 && f.weights < (c.num_params() * F32_BYTES) as u64);
        assert_eq!(f.optimizer, (2 * n * F32_BYTES) as u64);
        let (m, h, v) = (32, c.hidden_size, c.vocab_size);
        let probs = 2 * c.num_heads * 16 * 16;
        let per_layer = m * (11 * h + 4 * c.q_dim() + 3 * c.kv_dim() + 5 * c.intermediate_size + 2) + probs;
        // Adapters of q/k/v/o_proj, rank 2, in both layers.
        let adapters = 2 * (3 * (c.q_dim() + 2 * c.kv_dim() + h) + 4 * 2);
        assert_eq!(f.activations, ((2 * per_layer + m * (2 * h + 1) + m * v + m * adapters) * F32_BYTES) as u64);
        // Adapters checked at rank 1 for a rank 8 scale their rank-wide part.
        let scaled = TrainingFootprint::for_model(&model, shape, 4 * n, 2);
        assert_eq!(scaled.activations - f.activations, (m * 2 * 4 * (8 - 2) * F32_BYTES) as u64);
        let backward = (2 * m * v + m * h).max(n + m * h + probs + 2 * m * (c.q_dim() + c.kv_dim()));
        assert_eq!(f.backward, (backward * F32_BYTES) as u64);
        // The packed weights are pages of the file, which a budget counts as
        // available; the norms and adapters are tensors, loaded for good.
        let mapped: usize = model.named_buffers().iter().map(|(_, b)| b.bytes()).sum();
        assert_eq!(f.loaded, (resident - mapped) as u64);
        assert_eq!(f.beyond_loaded(), mapped as u64 + f.optimizer + f.activations + f.backward);
        // Adapters of rank 8 checked on these of rank 2 are not loaded yet.
        assert_eq!((scaled.loaded, scaled.weights - f.weights), (f.loaded, ((4 - 1) * n * F32_BYTES) as u64));
        let rank8 = LoraConfig { rank: 8, ..LoraConfig::default() };
        let model8 = load_model(&path, &LoadOptions { lora: Some(rank8), ..Default::default() }).unwrap().model;
        model8.freeze_except(&LoraConfig::is_adapter_param);
        let real = TrainingFootprint::for_model(&model8, shape, model8.num_trainable_parameters(), 2);
        assert_eq!((scaled.total(), scaled.activations), (real.total(), real.activations));
    }
}

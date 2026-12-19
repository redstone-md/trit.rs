//! Memory budgeting and pre-flight checks.

#[cfg(any(target_os = "linux", target_os = "android"))]
mod cgroup;
mod os;

use crate::dtype::{DType, F32_BYTES};
use crate::models::TransformerConfig;
use crate::nn::LoraConfig;
use crate::{bail, Result, TritError};

const KIB: u64 = 1 << 10;
const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// Available RAM and the share reserved for the OS.
#[derive(Debug, Clone, Copy)]
pub struct MemoryBudget {
    pub total: u64,
    pub available: u64,
}

impl MemoryBudget {
    /// Fixed budget: `total` bytes with 1 GiB reserved for the OS.
    pub fn new(total: u64) -> Self {
        Self { total, available: total.saturating_sub(GIB) }
    }

    pub fn from_gib(gib: u64) -> Self {
        Self::new(gib * GIB)
    }

    /// Query the operating system (`/proc/meminfo` on Linux, capped by the
    /// memory limits of the process's cgroup, as in a container;
    /// `GlobalMemoryStatusEx` on Windows; `sysctl` and the Mach VM statistics
    /// on macOS), falling back to 8 GiB elsewhere.
    pub fn detect() -> Self {
        os::query().unwrap_or_else(|| Self::from_gib(8))
    }

    /// Fail with [`TritError::OutOfMemory`] when `required` does not fit.
    pub fn check(&self, required: u64, what: &str) -> Result<()> {
        if required > self.available {
            return Err(TritError::OutOfMemory { requested: required, available: self.available, what: what.to_string() });
        }
        Ok(())
    }

    /// Longest KV cache (tokens) stored as `dtype` that fits next to `reserved`
    /// bytes, with the default checkpoints. Panics like [`TransformerConfig::kv_cache_bytes`].
    pub fn max_context(&self, cfg: &TransformerConfig, batch: usize, reserved: u64, dtype: DType) -> usize {
        // Recurrent (linear-attention) state is a fixed cost, the rest grows per token.
        let checkpoints = crate::models::KvCache::DEFAULT_CHECKPOINTS;
        let fixed = cfg.kv_cache_bytes(batch, 0, dtype, checkpoints);
        let per_token = (cfg.kv_cache_bytes(batch, 1, dtype, checkpoints) - fixed).max(1);
        (self.available.saturating_sub(reserved + fixed) / per_token) as usize
    }

    pub fn summary(&self) -> String {
        format!("{} total, {} available", format_bytes(self.total), format_bytes(self.available))
    }
}

/// Shape of one training micro-batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrainingShape {
    pub batch: usize,
    pub seq: usize,
}

/// Peak memory of one training step of [`crate::models::Transformer`].
///
/// The terms follow the autograd graph of this crate (all buffers `f32`):
/// the forward graph — including the fake-quantised copy of every latent
/// ternary weight and the attention probabilities — stays alive until the
/// backward pass, which in turn holds per-op gradient temporaries. The model
/// was checked against allocator measurements of real steps.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TrainingFootprint {
    /// Model weights (latent `f32`, or packed for a frozen packed base).
    pub weights: u64,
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
    /// * `latent_ternary` — ternary projections hold latent `f32` weights
    ///   (`false` for a frozen packed base, e.g. LoRA on a `.trit` file);
    /// * `optimizer_slots` — state buffers per trainable parameter (AdamW: 2).
    pub fn estimate(cfg: &TransformerConfig, shape: TrainingShape, trainable: usize, latent_ternary: bool, optimizer_slots: usize) -> Self {
        let (b, t) = (shape.batch, shape.seq);
        let m = b * t;
        let (h, q, kv, f, v, l) = (cfg.hidden_size, cfg.q_dim(), cfg.kv_dim(), cfg.intermediate_size, cfg.vocab_size, cfg.num_layers);
        let attention_probs = b * cfg.num_heads * t * t;

        let weights = if latent_ternary { (cfg.num_params() * F32_BYTES) as u64 } else { cfg.packed_bytes(F32_BYTES) };

        let mut per_layer = m * (11 * h + 4 * q + 3 * kv + 5 * f + 2) + attention_probs;
        if !cfg.quantize_activations {
            per_layer -= m * (5 * h + q + f);
        }
        if cfg.dropout > 0.0 {
            per_layer += 4 * m * h;
        }
        let ste_copies = if latent_ternary { cfg.ternary_params() } else { 0 };
        // Layers below the first adapted one record no graph: they save nothing.
        let graph_layers = l - cfg.lora.as_ref().map_or(0, LoraConfig::first_layer).min(l);
        let activations = ste_copies + graph_layers * per_layer + m * (2 * h + 1) + m * v;

        let embedding_grad = v * h;
        let backward = [
            2 * m * v + m * h + embedding_grad,
            trainable + embedding_grad + m * h,
            trainable + m * h + attention_probs + 2 * m * (q + kv),
        ]
        .into_iter()
        .max()
        .unwrap_or(0);

        let floats = |n: usize| (n * F32_BYTES) as u64;
        Self { weights, optimizer: floats(optimizer_slots * trainable), activations: floats(activations), backward: floats(backward) }
    }

    pub fn total(&self) -> u64 {
        self.weights + self.optimizer + self.activations + self.backward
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

/// Parse sizes such as `12G`, `11.5GiB`, `800M`, `4096` (bytes).
pub fn parse_bytes(text: &str) -> Result<u64> {
    let t = text.trim();
    let split = t.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(t.len());
    let (num, unit) = t.split_at(split);
    let value: f64 = num.parse().map_err(|_| TritError::config(format!("invalid size '{text}'")))?;
    let scale = match unit.trim().to_ascii_lowercase().as_str() {
        "" | "b" => 1,
        "k" | "kb" | "kib" => KIB,
        "m" | "mb" | "mib" => MIB,
        "g" | "gb" | "gib" => GIB,
        "t" | "tb" | "tib" => GIB * 1024,
        other => bail!(Config, "unknown size unit '{other}' in '{text}'"),
    };
    Ok((value * scale as f64) as u64)
}

/// Human-readable byte count.
pub fn format_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = bytes as f64;
    let mut unit = 0;
    while v >= 1024.0 && unit + 1 < UNITS.len() {
        v /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{v:.2} {}", UNITS[unit])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_checks() {
        let b = MemoryBudget::from_gib(8);
        assert_eq!(b.available, 7 * GIB);
        assert!(b.check(GIB, "x").is_ok());
        assert!(matches!(b.check(9 * GIB, "x"), Err(TritError::OutOfMemory { .. })));
        let cfg = TransformerConfig::new(100, 64, 2, 4, 2, 32);
        assert!(b.max_context(&cfg, 1, 0, DType::F16) > 1_000_000);
    }

    #[test]
    fn detected_memory_is_plausible() {
        let b = MemoryBudget::detect();
        assert!(b.total >= 256 * MIB && b.available > 0 && b.available <= b.total, "{b:?}");
        // Linux, macOS and Windows report the real RAM, not the fallback.
        if cfg!(any(target_os = "linux", target_os = "android", target_os = "macos", windows)) {
            assert!(os::query().is_some(), "{b:?}");
        }
    }

    #[test]
    fn training_footprint_grows_with_model_and_batch() {
        let cfg = TransformerConfig::new(1000, 128, 4, 4, 2, 256);
        let small = TrainingShape { batch: 1, seq: 64 };
        let big = TrainingShape { batch: 4, seq: 256 };
        let n = cfg.num_params();
        let a = TrainingFootprint::estimate(&cfg, small, n, true, 2);
        let b = TrainingFootprint::estimate(&cfg, big, n, true, 2);
        assert!(b.total() > a.total());
        assert_eq!(a.optimizer, (2 * n * F32_BYTES) as u64);
        // Persistent state alone is at least 16 bytes per parameter.
        assert!(a.total() >= (n * 16) as u64);
        let lora = TrainingFootprint::estimate(&cfg, small, n / 100, false, 2);
        assert!(lora.weights < a.weights && lora.total() < a.total());
    }

    #[test]
    fn adapters_on_upper_layers_save_only_their_activations() {
        let mut cfg = TransformerConfig::new(1000, 128, 4, 4, 2, 256);
        let shape = TrainingShape { batch: 2, seq: 64 };
        let mut estimate = |layers: Option<&str>| {
            cfg.lora = Some(LoraConfig { layers: layers.map(|l| l.parse().unwrap()), ..LoraConfig::default() });
            TrainingFootprint::estimate(&cfg, shape, 1000, false, 2)
        };
        let (all, upper, top) = (estimate(None), estimate(Some("2..")), estimate(Some("3..")));
        assert_eq!(estimate(Some("0..")), all);
        // Activations fall by the same amount for every layer left out.
        let (two, three) = (all.activations - upper.activations, all.activations - top.activations);
        assert!(two > 0 && 3 * two == 2 * three);
        assert_eq!((upper.weights, upper.optimizer, upper.backward), (all.weights, all.optimizer, all.backward));
    }

    #[test]
    fn size_parsing() {
        assert_eq!(parse_bytes("12G").unwrap(), 12 * GIB);
        assert_eq!(parse_bytes("1.5GiB").unwrap(), 3 * GIB / 2);
        assert_eq!(parse_bytes("800M").unwrap(), 800 * MIB);
        assert_eq!(parse_bytes("4096").unwrap(), 4096);
        assert!(parse_bytes("12X").is_err());
    }

    #[test]
    fn byte_formatting() {
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(3 * 1024 * 1024), "3.00 MiB");
    }
}

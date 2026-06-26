//! Memory management for Trit engine.
//!
//! Provides memory budget tracking and allocation strategies
//! for inference and training modes.

/// Memory budget for the Trit engine
#[derive(Debug, Clone)]
pub struct MemoryBudget {
    /// Total available RAM in bytes
    pub total_ram: u64,
    /// RAM reserved for OS (typically ~1GB)
    pub os_reserved: u64,
    /// RAM available for Trit runtime
    pub available: u64,
}

impl MemoryBudget {
    /// Create a new memory budget from total RAM
    pub fn new(total_ram: u64) -> Self {
        let os_reserved = 1024 * 1024 * 1024; // 1GB for OS
        let available = total_ram.saturating_sub(os_reserved);
        Self {
            total_ram,
            os_reserved,
            available,
        }
    }

    /// Create budget for specific RAM amount (in GB)
    pub fn from_gb(ram_gb: u64) -> Self {
        Self::new(ram_gb * 1024 * 1024 * 1024)
    }

    /// Check if there's enough memory for inference mode
    pub fn check_inference(&self, model_weights: u64, kv_cache: u64, activations: u64) -> bool {
        let required = model_weights + kv_cache + activations;
        required <= self.available
    }

    /// Check if there's enough memory for LoRA fine-tuning
    pub fn check_lora(
        &self,
        model_weights: u64,
        lora_adapters: u64,
        optimizer_state: u64,
        activations: u64,
    ) -> bool {
        let required = model_weights + lora_adapters + optimizer_state + activations;
        required <= self.available
    }

    /// Check if there's enough memory for full training
    pub fn check_training(
        &self,
        latent_weights: u64,
        gradients: u64,
        optimizer_momentum: u64,
        optimizer_variance: u64,
        activations: u64,
    ) -> bool {
        let required = latent_weights + gradients + optimizer_momentum + optimizer_variance + activations;
        required <= self.available
    }

    /// Calculate maximum sequence length for KV cache
    pub fn max_seq_len(
        &self,
        model_weights: u64,
        kv_per_token: usize,
        safety_margin: u64,
    ) -> usize {
        let remaining = self.available.saturating_sub(model_weights + safety_margin);
        if kv_per_token == 0 {
            return 0;
        }
        (remaining / kv_per_token as u64) as usize
    }

    /// Get human-readable summary
    pub fn summary(&self) -> String {
        format!(
            "Memory Budget: {}GB total, {}GB reserved for OS, {}GB available",
            self.total_ram / (1024 * 1024 * 1024),
            self.os_reserved / (1024 * 1024 * 1024),
            self.available / (1024 * 1024 * 1024),
        )
    }
}

impl Default for MemoryBudget {
    fn default() -> Self {
        Self::from_gb(8)
    }
}

/// Memory usage statistics
#[derive(Debug, Clone, Default)]
pub struct MemoryStats {
    /// Model weights (mmap'd, not counted in RSS)
    pub model_weights: u64,
    /// KV cache
    pub kv_cache: u64,
    /// Activations
    pub activations: u64,
    /// Gradient buffer (training only)
    pub gradients: u64,
    /// Optimizer state (training only)
    pub optimizer: u64,
}

impl MemoryStats {
    /// Total memory used
    pub fn total(&self) -> u64 {
        self.model_weights
            + self.kv_cache
            + self.activations
            + self.gradients
            + self.optimizer
    }

    /// Get human-readable summary
    pub fn summary(&self) -> String {
        let total = self.total() as f64 / (1024.0 * 1024.0);
        format!(
            "Memory Usage: {:.1}MB total (weights: {:.1}MB, kv: {:.1}MB, act: {:.1}MB, grad: {:.1}MB, opt: {:.1}MB)",
            total,
            self.model_weights as f64 / (1024.0 * 1024.0),
            self.kv_cache as f64 / (1024.0 * 1024.0),
            self.activations as f64 / (1024.0 * 1024.0),
            self.gradients as f64 / (1024.0 * 1024.0),
            self.optimizer as f64 / (1024.0 * 1024.0),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_memory_budget_8gb() {
        let budget = MemoryBudget::from_gb(8);
        assert_eq!(budget.total_ram, 8 * 1024 * 1024 * 1024);
        assert_eq!(budget.os_reserved, 1024 * 1024 * 1024);
        assert_eq!(budget.available, 7 * 1024 * 1024 * 1024);
    }

    #[test]
    fn test_inference_check() {
        let budget = MemoryBudget::from_gb(8);

        // 3B model: ~1.1GB weights + 256MB kv + 100MB activations
        let weights = 1100 * 1024 * 1024;
        let kv = 256 * 1024 * 1024;
        let act = 100 * 1024 * 1024;

        assert!(budget.check_inference(weights, kv, act));
    }

    #[test]
    fn test_max_seq_len() {
        let budget = MemoryBudget::from_gb(8);
        let weights = 1100 * 1024 * 1024; // 1.1GB
        let kv_per_token = 1536; // 1.5KB per token

        let max_seq = budget.max_seq_len(weights, kv_per_token, 100 * 1024 * 1024);
        // Should be around 3.5M tokens (limited by available memory)
        assert!(max_seq > 1000);
    }
}

//! Memory budgeting and pre-flight checks.

use crate::models::TransformerConfig;
use crate::{Result, TritError};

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

    /// Query the operating system (`/proc/meminfo` on Linux), falling back to 8 GiB.
    pub fn detect() -> Self {
        Self::from_meminfo().unwrap_or_else(|| Self::from_gib(8))
    }

    fn from_meminfo() -> Option<Self> {
        let info = std::fs::read_to_string("/proc/meminfo").ok()?;
        let field = |key: &str| {
            info.lines()
                .find(|l| l.starts_with(key))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<u64>().ok())
                .map(|kb| kb * 1024)
        };
        Some(Self { total: field("MemTotal:")?, available: field("MemAvailable:")? })
    }

    /// Fail with [`TritError::OutOfMemory`] when `required` does not fit.
    pub fn check(&self, required: u64, what: &str) -> Result<()> {
        if required > self.available {
            return Err(TritError::OutOfMemory { requested: required, available: self.available, what: what.to_string() });
        }
        Ok(())
    }

    /// Longest KV cache (tokens) that fits next to `reserved` bytes.
    pub fn max_context(&self, cfg: &TransformerConfig, batch: usize, reserved: u64) -> usize {
        let per_token = cfg.kv_cache_bytes(batch, 1).max(1);
        (self.available.saturating_sub(reserved) / per_token) as usize
    }

    pub fn summary(&self) -> String {
        format!("{} total, {} available", format_bytes(self.total), format_bytes(self.available))
    }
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
        assert!(b.max_context(&cfg, 1, 0) > 1_000_000);
        assert!(MemoryBudget::detect().total > 0);
    }

    #[test]
    fn byte_formatting() {
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(3 * 1024 * 1024), "3.00 MiB");
    }
}

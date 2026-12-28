//! Memory budgeting and pre-flight checks.

#[cfg(any(target_os = "linux", target_os = "android"))]
mod cgroup;
mod footprint;
mod os;

pub use footprint::{module_bytes, TrainingFootprint, TrainingShape, TrainingWeights};

use crate::dtype::DType;
use crate::models::TransformerConfig;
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

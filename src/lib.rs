//! # Trit
//!
//! Ternary (1-bit) LLM inference and training engine.
//! Optimized for commodity CPU with AVX2 SIMD support.
//!
//! ## Architecture
//!
//! - **3-bit encoding**: Weights stored as `{-1, 0, +1}` in 3-bit packed format
//! - **XNOR-GEMM**: Matrix multiplication via XNOR + popcount
//! - **Memory-mapped weights**: Zero-copy model loading
//! - **Popcnt validation**: Hardware error detection on every unpack

pub mod quant;
pub mod gemm;
pub mod model;
pub mod inference;
pub mod memory;
pub mod lora;
pub mod converter;
pub mod training;
pub mod data;

/// Ternary value: -1, 0, or +1
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i8)]
pub enum Ternary {
    Neg = -1,
    Zero = 0,
    Pos = 1,
}

impl Ternary {
    /// Convert from i8 value
    pub fn from_i8(v: i8) -> Option<Self> {
        match v {
            -1 => Some(Ternary::Neg),
            0 => Some(Ternary::Zero),
            1 => Some(Ternary::Pos),
            _ => None,
        }
    }

    /// Convert to i8
    pub fn to_i8(self) -> i8 {
        self as i8
    }
}

/// Error types for trit operations
#[derive(Debug)]
pub enum TritError {
    /// Invalid packed weight pattern (bit rot or corruption)
    InvalidPackedWeight { byte_index: usize, byte_value: u8 },
    /// Model file format error
    InvalidModelFormat(String),
    /// I/O error
    Io(String),
    /// Memory allocation error
    OutOfMemory { requested: usize, available: usize },
    /// Invalid tensor shape
    InvalidShape { expected: String, got: String },
}

impl std::fmt::Display for TritError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TritError::InvalidPackedWeight { byte_index, byte_value } => {
                write!(f, "Invalid packed weight at byte {}: 0x{:02X}", byte_index, byte_value)
            }
            TritError::InvalidModelFormat(msg) => write!(f, "Invalid model format: {}", msg),
            TritError::Io(e) => write!(f, "IO error: {}", e),
            TritError::OutOfMemory { requested, available } => {
                write!(f, "Out of memory: requested {} bytes, available {} bytes", requested, available)
            }
            TritError::InvalidShape { expected, got } => {
                write!(f, "Invalid shape: expected {}, got {}", expected, got)
            }
        }
    }
}

impl std::error::Error for TritError {}

impl From<std::io::Error> for TritError {
    fn from(e: std::io::Error) -> Self {
        TritError::Io(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, TritError>;

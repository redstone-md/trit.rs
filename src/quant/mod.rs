//! Quantization manager for ternary weight packing.
//!
//! Handles conversion between float weights and 3-bit ternary format.
//! Uses popcnt validation for hardware error detection.

use crate::{Ternary, TritError, Result};

/// Packed ternary matrix stored in 3-bit format.
///
/// Each byte contains 2 ternary weights:
/// - Bits [7:5] = weight 1 (3 bits)
/// - Bits [4:2] = weight 0 (3 bits)
/// - Bits [1:0] = reserved (must be 0)
///
/// Valid 3-bit patterns: 001 (-1), 010 (0), 100 (+1)
/// Invalid patterns: 011, 101, 110, 111 (detected via popcnt)
#[derive(Debug, Clone)]
pub struct TernaryMatrix {
    /// Packed data: 2 weights per byte
    data: Vec<u8>,
    /// Number of rows
    rows: usize,
    /// Number of columns
    cols: usize,
    /// Scale factor (absmean of original weights)
    scale: f32,
}

impl TernaryMatrix {
    /// Create a new empty ternary matrix
    pub fn new(rows: usize, cols: usize) -> Self {
        let num_weights = rows * cols;
        let packed_size = (num_weights + 1) / 2; // 2 weights per byte
        Self {
            data: vec![0u8; packed_size],
            rows,
            cols,
            scale: 1.0,
        }
    }

    /// Create from packed data with validation
    pub fn from_packed(data: Vec<u8>, rows: usize, cols: usize, scale: f32) -> Result<Self> {
        let expected_size = (rows * cols + 1) / 2;
        if data.len() != expected_size {
            return Err(TritError::InvalidShape {
                expected: format!("{} bytes", expected_size),
                got: format!("{} bytes", data.len()),
            });
        }

        // Validate all packed weights
        Self::validate_packed(&data)?;

        Ok(Self { data, rows, cols, scale })
    }

    /// Validate packed data using popcnt
    ///
    /// Each 3-bit group must contain exactly one '1' bit.
    /// This is checked via: count_ones() == 1
    pub fn validate_packed(data: &[u8]) -> Result<()> {
        for (i, &byte) in data.iter().enumerate() {
            // Extract two 3-bit groups
            let w1 = (byte >> 5) & 0x07;
            let w0 = (byte >> 2) & 0x07;

            if w1.count_ones() != 1 {
                return Err(TritError::InvalidPackedWeight {
                    byte_index: i,
                    byte_value: byte,
                });
            }
            if w0.count_ones() != 1 {
                return Err(TritError::InvalidPackedWeight {
                    byte_index: i,
                    byte_value: byte,
                });
            }
        }
        Ok(())
    }

    /// Quantize float weights to ternary format
    ///
    /// Uses absmean quantization:
    /// 1. Compute scale = mean(|weights|)
    /// 2. Ternarize: sign(w / scale)
    /// 3. Pack into 3-bit format
    pub fn quantize(weights: &[f32], rows: usize, cols: usize) -> Result<Self> {
        if weights.len() != rows * cols {
            return Err(TritError::InvalidShape {
                expected: format!("{} elements", rows * cols),
                got: format!("{} elements", weights.len()),
            });
        }

        // Compute absmean scale
        let sum_abs: f32 = weights.iter().map(|w| w.abs()).sum();
        let scale = if weights.is_empty() {
            1.0
        } else {
            sum_abs / weights.len() as f32
        };

        // Avoid division by zero
        let scale = if scale < 1e-7 { 1e-7 } else { scale };

        // Ternarize and pack
        let mut matrix = Self::new(rows, cols);
        matrix.scale = scale;

        for (i, &w) in weights.iter().enumerate() {
            let ternary = if w / scale > 0.5 {
                Ternary::Pos
            } else if w / scale < -0.5 {
                Ternary::Neg
            } else {
                Ternary::Zero
            };
            matrix.set_weight(i, ternary);
        }

        Ok(matrix)
    }

    /// Get number of weights (rows × cols)
    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    /// Check if matrix is empty
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Get matrix dimensions
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Get scale factor
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Set scale factor
    pub fn set_scale(&mut self, scale: f32) {
        self.scale = scale;
    }

    /// Get packed data
    pub fn packed_data(&self) -> &[u8] {
        &self.data
    }

    /// Get mutable packed data
    pub fn packed_data_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }

    /// Get a single weight by index
    pub fn weight(&self, idx: usize) -> Ternary {
        let byte_idx = idx / 2;
        let bit_offset = if idx % 2 == 0 { 5 } else { 2 };
        let bits = (self.data[byte_idx] >> bit_offset) & 0x07;

        match bits {
            0b001 => Ternary::Neg,
            0b010 => Ternary::Zero,
            0b100 => Ternary::Pos,
            _ => unreachable!("Invalid packed weight in validated matrix"),
        }
    }

    /// Set a single weight by index
    pub fn set_weight(&mut self, idx: usize, value: Ternary) {
        let byte_idx = idx / 2;
        let bit_offset = if idx % 2 == 0 { 5 } else { 2 };
        let bits: u8 = match value {
            Ternary::Neg => 0b001,
            Ternary::Zero => 0b010,
            Ternary::Pos => 0b100,
        };

        // Clear the 3 bits and set new value
        self.data[byte_idx] &= !(0x07 << bit_offset);
        self.data[byte_idx] |= bits << bit_offset;
    }

    /// Unpack all weights to i8 array
    pub fn unpack_to_i8(&self) -> Vec<i8> {
        let mut result = Vec::with_capacity(self.len());
        for i in 0..self.len() {
            result.push(self.weight(i).to_i8());
        }
        result
    }

    /// Unpack a chunk of weights for GEMM operations
    ///
    /// Returns (signs_i8, num_valid) where signs_i8 contains
    /// the unpacked values and num_valid is the count of valid weights.
    pub fn unpack_chunk(&self, offset: usize, count: usize) -> (Vec<i8>, usize) {
        let mut signs = Vec::with_capacity(count);
        let mut valid = 0;

        for i in 0..count {
            let idx = offset + i;
            if idx < self.len() {
                let w = self.weight(idx);
                signs.push(w.to_i8());
                if w != Ternary::Zero {
                    valid += 1;
                }
            } else {
                signs.push(0);
            }
        }

        (signs, valid)
    }
}

impl std::fmt::Display for TernaryMatrix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "TernaryMatrix({}×{}, scale={:.4}, packed={}B)",
            self.rows,
            self.cols,
            self.scale,
            self.data.len()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ternary_conversion() {
        assert_eq!(Ternary::Neg.to_i8(), -1);
        assert_eq!(Ternary::Zero.to_i8(), 0);
        assert_eq!(Ternary::Pos.to_i8(), 1);

        assert_eq!(Ternary::from_i8(-1), Some(Ternary::Neg));
        assert_eq!(Ternary::from_i8(0), Some(Ternary::Zero));
        assert_eq!(Ternary::from_i8(1), Some(Ternary::Pos));
        assert_eq!(Ternary::from_i8(2), None);
    }

    #[test]
    fn test_packing_roundtrip() {
        let weights = vec![1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0];
        let matrix = TernaryMatrix::quantize(&weights, 2, 4).unwrap();

        // Verify unpacked values
        let unpacked = matrix.unpack_to_i8();
        assert_eq!(unpacked, vec![1, -1, 0, 1, -1, 0, 1, -1]);
    }

    #[test]
    fn test_validation_catches_invalid() {
        // Create valid packed data first
        let weights = vec![1.0, -1.0, 0.0, 1.0];
        let mut matrix = TernaryMatrix::quantize(&weights, 2, 2).unwrap();

        // Corrupt a byte (set invalid pattern 011)
        matrix.packed_data_mut()[0] = 0x07; // 00000111 - both groups invalid

        let result = TernaryMatrix::validate_packed(matrix.packed_data());
        assert!(result.is_err());
    }

    #[test]
    fn test_quantize_scale() {
        let weights = vec![2.0, -2.0, 0.5, -0.5];
        let matrix = TernaryMatrix::quantize(&weights, 2, 2).unwrap();

        // absmean = (2 + 2 + 0.5 + 0.5) / 4 = 1.25
        assert!((matrix.scale() - 1.25).abs() < 1e-6);
    }

    #[test]
    fn test_zero_weights() {
        let weights = vec![0.0, 0.0, 0.0, 0.0];
        let matrix = TernaryMatrix::quantize(&weights, 2, 2).unwrap();

        // All zeros should be Ternary::Zero
        for i in 0..4 {
            assert_eq!(matrix.weight(i), Ternary::Zero);
        }
    }
}

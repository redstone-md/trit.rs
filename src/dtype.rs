//! Storage data types and half-precision conversions.

use serde::{Deserialize, Serialize};

use crate::{Result, TritError};

/// Element type of a serialised tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DType {
    F32,
    F16,
    BF16,
    /// Ternary weights in the 3-bit popcount-validated packing (2 weights per byte).
    Ternary3,
}

impl DType {
    /// Name used in safetensors headers.
    pub fn safetensors_name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::Ternary3 => "U8",
        }
    }

    pub fn from_safetensors_name(name: &str) -> Result<Self> {
        match name {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            other => Err(TritError::format(format!("unsupported safetensors dtype {other}"))),
        }
    }

    /// Bytes per element for the floating point types.
    pub fn float_size(self) -> Option<usize> {
        match self {
            Self::F32 => Some(4),
            Self::F16 | Self::BF16 => Some(2),
            Self::Ternary3 => None,
        }
    }

    /// Decode little-endian bytes of this float type into `f32` values.
    pub fn decode_f32(self, bytes: &[u8]) -> Result<Vec<f32>> {
        let out = match self {
            Self::F32 => bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            Self::F16 => bytes.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            Self::BF16 => bytes.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            Self::Ternary3 => return Err(TritError::format("ternary data is not a float type")),
        };
        Ok(out)
    }

    /// Encode `f32` values as little-endian bytes of this float type.
    pub fn encode_f32(self, values: &[f32]) -> Result<Vec<u8>> {
        let out = match self {
            Self::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            Self::F16 => values.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect(),
            Self::BF16 => values.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect(),
            Self::Ternary3 => return Err(TritError::format("ternary data is not a float type")),
        };
        Ok(out)
    }
}

impl std::str::FromStr for DType {
    type Err = TritError;

    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "f32" | "fp32" | "float32" => Ok(Self::F32),
            "f16" | "fp16" | "float16" => Ok(Self::F16),
            "bf16" | "bfloat16" => Ok(Self::BF16),
            "ternary" | "ternary3" | "t3" => Ok(Self::Ternary3),
            other => Err(TritError::config(format!("unknown dtype '{other}'"))),
        }
    }
}

/// IEEE-754 binary32 → binary16 with round-to-nearest-even and subnormal support.
pub fn f32_to_f16(value: f32) -> u16 {
    let x = value.to_bits();
    let sign = x & 0x8000_0000;
    let exp = x & 0x7F80_0000;
    let man = x & 0x007F_FFFF;
    let half_sign = sign >> 16;

    if exp == 0x7F80_0000 {
        let nan_bit = if man == 0 { 0 } else { 0x0200 };
        return (half_sign | 0x7C00 | nan_bit | (man >> 13)) as u16;
    }

    let unbiased = ((exp >> 23) as i32) - 127;
    let half_exp = unbiased + 15;
    if half_exp >= 0x1F {
        return (half_sign | 0x7C00) as u16;
    }
    if half_exp <= 0 {
        if 14 - half_exp > 24 {
            return half_sign as u16;
        }
        let man = man | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let mut half_man = man >> shift;
        let round_bit = 1u32 << (shift - 1);
        if (man & round_bit) != 0 && (man & (3 * round_bit - 1)) != 0 {
            half_man += 1;
        }
        return (half_sign | half_man) as u16;
    }

    let half_exp = (half_exp as u32) << 10;
    let half_man = man >> 13;
    let round_bit = 0x0000_1000;
    let base = half_sign | half_exp | half_man;
    if (man & round_bit) != 0 && (man & (3 * round_bit - 1)) != 0 {
        (base + 1) as u16
    } else {
        base as u16
    }
}

/// IEEE-754 binary16 → binary32 (exact).
pub fn f16_to_f32(h: u16) -> f32 {
    let h = h as u32;
    let sign = (h & 0x8000) << 16;
    let exp = h & 0x7C00;
    let man = h & 0x03FF;

    if h & 0x7FFF == 0 {
        return f32::from_bits(sign);
    }
    if exp == 0x7C00 {
        return f32::from_bits(sign | 0x7F80_0000 | (man << 13));
    }
    if exp == 0 {
        let e = (man as u16).leading_zeros() - 6;
        let exp = (127 - 15 - e) << 23;
        let man = (man << (14 + e)) & 0x007F_FFFF;
        return f32::from_bits(sign | exp | man);
    }
    let exp = (((exp >> 10) as i32 - 15 + 127) as u32) << 23;
    f32::from_bits(sign | exp | (man << 13))
}

/// bfloat16 → binary32 (exact).
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// binary32 → bfloat16 with round-to-nearest-even.
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let rounding = 0x7FFF + ((bits >> 16) & 1);
    ((bits + rounding) >> 16) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_exact_values() {
        for v in [0.0f32, -0.0, 1.0, -1.0, 0.5, 2.0, 65504.0, -3.25, 6.1035156e-5, 5.9604645e-8] {
            assert_eq!(f16_to_f32(f32_to_f16(v)), v, "value {v}");
        }
    }

    #[test]
    fn f16_rounding_and_overflow() {
        let v = 0.1f32;
        assert!((f16_to_f32(f32_to_f16(v)) - v).abs() < 1e-4);
        assert!(f16_to_f32(f32_to_f16(1e6)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    fn bf16_roundtrip() {
        for v in [1.0f32, -2.5, 3.0e38, 1.0e-30] {
            let back = bf16_to_f32(f32_to_bf16(v));
            assert!(((back - v) / v).abs() < 1e-2);
        }
    }

    #[test]
    fn dtype_codec_roundtrip() {
        let vals = [1.0f32, -0.25, 7.5];
        for dt in [DType::F32, DType::F16, DType::BF16] {
            let bytes = dt.encode_f32(&vals).unwrap();
            assert_eq!(dt.decode_f32(&bytes).unwrap(), vals);
        }
    }
}

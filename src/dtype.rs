//! Storage data types and half-precision conversions.

use serde::{Deserialize, Serialize};

use crate::{Result, TritError};

/// Size of one `f32` element in bytes.
pub const F32_BYTES: usize = std::mem::size_of::<f32>();
/// Size of one 16-bit float element in bytes.
pub const HALF_BYTES: usize = std::mem::size_of::<u16>();

/// Element type of a serialised tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DType {
    F32,
    F16,
    BF16,
    /// Ternary weights in the 3-bit popcount-validated packing (2 weights per byte).
    Ternary3,
    /// Ternary weights in the 2-bit planar compute packing (4 weights per byte,
    /// rows padded to 128-weight blocks).
    Ternary2,
    /// Signed 8-bit codes with an `f16` scale per 32 values (`Q8Matrix`);
    /// the scales are a `<name>.block_scales` companion tensor.
    Q8,
}

impl DType {
    /// Name used in safetensors headers.
    pub fn safetensors_name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::Ternary3 | Self::Ternary2 | Self::Q8 => "U8",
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

    /// Whether this is a packed ternary type.
    pub fn is_ternary(self) -> bool {
        matches!(self, Self::Ternary3 | Self::Ternary2)
    }

    /// Bytes per element for the floating point types.
    pub fn float_size(self) -> Option<usize> {
        match self {
            Self::F32 => Some(F32_BYTES),
            Self::F16 | Self::BF16 => Some(HALF_BYTES),
            Self::Ternary3 | Self::Ternary2 | Self::Q8 => None,
        }
    }

    /// Decode little-endian bytes of this float type into `f32` values.
    pub fn decode_f32(self, bytes: &[u8]) -> Result<Vec<f32>> {
        let half = |f: fn(u16) -> f32| bytes.chunks_exact(HALF_BYTES).map(|c| f(u16::from_le_bytes([c[0], c[1]]))).collect();
        Ok(match self {
            Self::F32 => bytes.chunks_exact(F32_BYTES).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            Self::F16 => half(f16_to_f32),
            Self::BF16 => half(bf16_to_f32),
            Self::Ternary3 | Self::Ternary2 | Self::Q8 => return Err(Self::not_float()),
        })
    }

    /// Encode `f32` values as little-endian bytes of this float type.
    pub fn encode_f32(self, values: &[f32]) -> Result<Vec<u8>> {
        let half = |f: fn(f32) -> u16| values.iter().flat_map(|&v| f(v).to_le_bytes()).collect();
        Ok(match self {
            Self::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            Self::F16 => half(f32_to_f16),
            Self::BF16 => half(f32_to_bf16),
            Self::Ternary3 | Self::Ternary2 | Self::Q8 => return Err(Self::not_float()),
        })
    }

    fn not_float() -> TritError {
        TritError::format("packed (ternary or q8) data is not a float type")
    }
}

/// A 16-bit float encoding, stored little-endian and widened in registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Half {
    F16,
    BF16,
}

impl Half {
    /// The encoding of a 16-bit `dtype`.
    pub fn of(dtype: DType) -> Option<Self> {
        match dtype {
            DType::F16 => Some(Self::F16),
            DType::BF16 => Some(Self::BF16),
            _ => None,
        }
    }

    pub fn dtype(self) -> DType {
        match self {
            Self::F16 => DType::F16,
            Self::BF16 => DType::BF16,
        }
    }

    pub fn decode(self, bits: u16) -> f32 {
        match self {
            Self::F16 => f16_to_f32(bits),
            Self::BF16 => bf16_to_f32(bits),
        }
    }

    pub fn encode(self, value: f32) -> u16 {
        match self {
            Self::F16 => f32_to_f16(value),
            Self::BF16 => f32_to_bf16(value),
        }
    }

    /// Element `i` of little-endian 16-bit data.
    #[inline]
    pub fn get(self, data: &[u8], i: usize) -> f32 {
        self.decode(u16::from_le_bytes([data[2 * i], data[2 * i + 1]]))
    }

    /// Encode `src` into `dst` (`2 · src.len()` bytes).
    pub fn encode_into(self, src: &[f32], dst: &mut [u8]) {
        assert_eq!(dst.len(), src.len() * HALF_BYTES, "destination has wrong size");
        for (d, &v) in dst.chunks_exact_mut(HALF_BYTES).zip(src) {
            d.copy_from_slice(&self.encode(v).to_le_bytes());
        }
    }
}

impl std::fmt::Display for DType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::Ternary3 => "ternary3",
            Self::Ternary2 => "ternary2",
            Self::Q8 => "q8",
        })
    }
}

impl std::str::FromStr for DType {
    type Err = TritError;

    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "f32" | "fp32" | "float32" => Ok(Self::F32),
            "f16" | "fp16" | "float16" => Ok(Self::F16),
            "bf16" | "bfloat16" => Ok(Self::BF16),
            "ternary3" | "t3" => Ok(Self::Ternary3),
            "ternary" | "ternary2" | "t2" => Ok(Self::Ternary2),
            "q8" | "q8_0" | "int8" => Ok(Self::Q8),
            other => Err(TritError::config(format!("unknown dtype '{other}'"))),
        }
    }
}

/// Round-to-nearest-even decision for a mantissa truncated below `round_bit`.
#[inline]
fn round_up(man: u32, round_bit: u32) -> bool {
    (man & round_bit) != 0 && (man & (3 * round_bit - 1)) != 0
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
        let half_man = (man >> shift) + u32::from(round_up(man, 1 << (shift - 1)));
        return (half_sign | half_man) as u16;
    }

    let base = half_sign | ((half_exp as u32) << 10) | (man >> 13);
    (base + u32::from(round_up(man, 0x1000))) as u16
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

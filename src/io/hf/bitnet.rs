//! Packed ternary weights of BitNet checkpoints (`quant_method: bitnet`):
//! four rows of 2-bit codes in every byte row, and one scale per matrix.

use serde_json::Value;

use super::HfModel;
use crate::quant::{PackedTernary, TernaryLayout};
use crate::{bail, Result};

/// Rows of the matrix in a byte.
const ROWS_PER_BYTE: usize = 4;
/// Name of the scale stored next to a packed `weight`.
pub(super) const SCALE: &str = "weight_scale";

/// What the `weight_scale` of a checkpoint is to its codes. The layer classes
/// of `transformers` disagree, and only the configuration tells which one a
/// checkpoint was written for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BitnetScale {
    /// `AutoBitLinear` multiplies by it (BitNet b1.58 2B4T).
    Multiply,
    /// `BitLinear`, the default, divides by it (Falcon-E, Falcon3-1.58bit).
    Divide,
}

impl BitnetScale {
    /// The `quantization_config` of a BitNet checkpoint; `None` for any other.
    pub(super) fn parse(q: &Value) -> Result<Option<Self>> {
        if q["quant_method"] != "bitnet" {
            return Ok(None);
        }
        if q["use_rms_norm"] == true {
            bail!(Config, "BitNet layers that normalise their inputs (use_rms_norm) are not supported");
        }
        let kept = q["modules_to_not_convert"].as_array().into_iter().flatten().filter_map(Value::as_str);
        if let Some(module) = kept.into_iter().find(|m| ["_proj", "mlp", "self_attn", "layers"].iter().any(|part| m.contains(part))) {
            bail!(Config, "BitNet models that keep '{module}' unquantised (modules_to_not_convert) are not supported");
        }
        match q["linear_class"].as_str() {
            None | Some("bitlinear") => Ok(Some(Self::Divide)),
            Some("autobitlinear") => Ok(Some(Self::Multiply)),
            Some(other) => bail!(Config, "BitNet linear_class '{other}' is not supported"),
        }
    }

    /// The magnitude of the ternary weights for the stored `scale`.
    fn magnitude(self, scale: f32) -> f32 {
        match self {
            Self::Multiply => scale,
            Self::Divide => 1.0 / scale,
        }
    }
}

impl HfModel {
    /// The ternary matrix `name` of a BitNet checkpoint, if it is stored packed.
    pub(super) fn packed_bitnet(&self, name: &str) -> Option<Result<PackedTernary>> {
        let convention = self.bitnet?;
        let (shard, hf) = self.locate(name)?;
        let scale = self.locate_raw(&format!("{}.{SCALE}", hf.strip_suffix(".weight")?));
        let raw = shard.raw(&hf);
        if scale.is_none() && raw.is_none() {
            return None;
        }
        Some((|| match (raw, scale) {
            (Some((dtype, shape, bytes)), Some(scale)) => unpack(dtype, shape, &bytes, &scale?.to_vec(), convention),
            (Some(_), None) => bail!(Format, "packed BitNet weights have no {SCALE}"),
            (None, _) => bail!(Config, "BitNet weights stored as floats with a {SCALE} are not supported"),
        })())
    }
}

/// The matrix of packed codes `bytes` (`[rows / 4, cols]`): byte row `r` holds
/// row `i · rows / 4 + r` in its bits `2i` and `2i + 1`, as the weight plus one.
fn unpack(dtype: &str, shape: &[usize], bytes: &[u8], scale: &[f32], convention: BitnetScale) -> Result<PackedTernary> {
    let (&[byte_rows, cols], "U8") = (shape, dtype) else {
        bail!(Format, "packed BitNet weights must be a U8 matrix, not {dtype} {shape:?}");
    };
    let &[scale] = scale else { bail!(Format, "the {SCALE} of packed BitNet weights holds {} values, not one", scale.len()) };
    let magnitude = convention.magnitude(scale);
    if !(scale.is_finite() && scale > 0.0 && magnitude.is_finite()) {
        bail!(Format, "{SCALE} {scale} is not a positive number");
    }
    if bytes.iter().any(|b| b & (b >> 1) & 0b0101_0101 != 0) {
        bail!(Format, "packed BitNet weights hold the code 3, which is no ternary value");
    }
    let mut codes = Vec::with_capacity(bytes.len() * ROWS_PER_BYTE);
    for i in 0..ROWS_PER_BYTE {
        codes.extend(bytes.iter().map(|b| ((b >> (2 * i)) & 3) as i8 - 1));
    }
    PackedTernary::from_ternary(&codes, byte_rows * ROWS_PER_BYTE, cols, magnitude, TernaryLayout::COMPUTE)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn the_layer_class_decides_what_the_scale_means() {
        let parse = |q: Value| BitnetScale::parse(&q);
        assert_eq!(parse(Value::Null).unwrap(), None);
        assert_eq!(parse(json!({"quant_method": "gptq"})).unwrap(), None);
        for (class, scale) in [(json!("autobitlinear"), BitnetScale::Multiply), (json!("bitlinear"), BitnetScale::Divide)] {
            assert_eq!(parse(json!({"quant_method": "bitnet", "linear_class": class})).unwrap(), Some(scale));
        }
        let falcon = json!({"quant_method": "bitnet", "modules_to_not_convert": ["lm_head"]});
        assert_eq!(parse(falcon).unwrap(), Some(BitnetScale::Divide));
        for (key, value) in [("linear_class", json!("other")), ("use_rms_norm", json!(true)), ("modules_to_not_convert", json!(["o_proj"]))]
        {
            let e = parse(json!({"quant_method": "bitnet", key: value})).unwrap_err().to_string();
            assert!(e.contains(key), "{e}");
        }
    }

    /// Every row and bit position lands where `transformers`' `unpack_weights` puts it.
    #[test]
    fn codes_unpack_to_the_rows_they_were_packed_from() {
        // Rows of codes + 1: [0, 1], [1, 2] | [2, 0], [0, 0] | [1, 1], [2, 1] | [0, 2], [2, 2].
        let bytes = [0b00_01_10_00, 0b10_01_00_01, 0b10_10_00_01, 0b10_01_00_10];
        let p = unpack("U8", &[2, 2], &bytes, &[4.0], BitnetScale::Divide).unwrap();
        assert_eq!((p.shape(), p.scale()), ((8, 2), 0.25));
        let expected = [-1, 0, 0, 1, 1, -1, -1, -1, 0, 0, 1, 0, -1, 1, 1, 1].map(|c| c as f32 * 0.25);
        assert_eq!(p.to_f32(), expected);
        assert_eq!(unpack("U8", &[2, 2], &bytes, &[4.0], BitnetScale::Multiply).unwrap().scale(), 4.0);
    }

    #[test]
    fn malformed_packings_are_refused() {
        let error = |dtype, shape: &[usize], byte: u8, scale: &[f32]| {
            let bytes = vec![byte; shape.iter().product()];
            unpack(dtype, shape, &bytes, scale, BitnetScale::Divide).unwrap_err().to_string()
        };
        for shift in [0, 2, 4, 6] {
            assert!(error("U8", &[2, 4], 3 << shift, &[1.0]).contains("code 3"));
        }
        for scale in [0.0, -1.0, f32::NAN, f32::INFINITY, 1e-45] {
            assert!(error("U8", &[2, 4], 0, &[scale]).contains("not a positive number"), "{scale}");
        }
        assert!(error("U8", &[2, 4], 0, &[1.0; 2]).contains("holds 2 values"));
        assert!(error("U8", &[2, 4], 0, &[]).contains("holds 0 values"));
        assert!(error("U8", &[8], 0, &[1.0]).contains("must be a U8 matrix"));
        assert!(error("I8", &[2, 4], 0, &[1.0]).contains("not I8"));
    }
}

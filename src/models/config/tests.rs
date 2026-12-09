use super::*;
use crate::dtype::DType;

#[test]
fn presets_validate_and_roundtrip_json() {
    for p in preset_names() {
        let c = TransformerConfig::preset(p, 1000).unwrap();
        c.validate().unwrap();
        let back: TransformerConfig = serde_json::from_str(&serde_json::to_string(&c).unwrap()).unwrap();
        assert_eq!(back, c);
    }
    assert!(TransformerConfig::preset("huge", 10).is_err());
}

#[test]
fn invalid_heads_are_rejected() {
    let mut c = TransformerConfig::new(10, 64, 1, 4, 3, 16);
    assert!(c.validate().is_err());
    c.num_kv_heads = 2;
    assert!(c.validate().is_ok());
}

#[test]
fn sizes() {
    let c = TransformerConfig::new(100, 64, 2, 4, 2, 32);
    assert_eq!(c.intermediate_size, 192);
    assert_eq!(c.kv_cache_bytes(1, 10, DType::F32, 4), 2 * 2 * 10 * 32 * 4);
    assert_eq!(c.kv_cache_bytes(1, 10, DType::F16, 4), 2 * 2 * 10 * 32 * 2);
    assert!(c.packed_bytes(2) < (c.num_params() * 4) as u64);
}

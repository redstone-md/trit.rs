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

/// Gemma 4 E2B/E4B KV sharing: the last layers reuse the keys and values of
/// the last earlier layer of their span and cache nothing themselves.
#[test]
fn kv_sharing_sources_and_validation() {
    let mut c = TransformerConfig::new(100, 64, 6, 4, 2, 32);
    let (s, f) = (LayerAttention::Sliding, LayerAttention::Full);
    (c.layer_types, c.sliding_window, c.kv_shared_layers) = (vec![s, f, s, s, f, s], Some(4), 3);
    c.validate().unwrap();
    assert_eq!((0..6).map(|i| c.kv_source(i)).collect::<Vec<_>>(), [None, None, None, Some(2), Some(1), Some(2)]);
    assert!(!c.kv_shared(2) && c.kv_shared(3));
    // Three of six layers cache 2 heads × 16 keys and values.
    assert_eq!(c.kv_cache_bytes(1, 10, DType::F32, 0), 3 * 2 * 10 * 32 * 4);
    // Shared layers have no key and value projections or key norm.
    c.qk_norm = true;
    assert_eq!(c.layer_projection_shapes(3).len() + 2, c.layer_projection_shapes(2).len());
    assert_eq!(c.layer_block_params(2) - c.layer_block_params(3), 2 * 32 * 64 + 16);
    c.double_wide_shared_mlp = true;
    assert_eq!((c.layer_intermediate_size(2), c.layer_intermediate_size(3)), (c.intermediate_size, 2 * c.intermediate_size));
    let back: TransformerConfig = serde_json::from_str(&serde_json::to_string(&c).unwrap()).unwrap();
    assert_eq!(back, c);

    // Every shared span needs a source, and some layer must compute keys.
    c.layer_types = vec![s, s, s, f, s, f];
    assert!(c.validate().is_err());
    c.kv_shared_layers = 6;
    assert!(c.validate().is_err());
    (c.layer_types, c.kv_shared_layers) = (vec![LayerAttention::Linear, f, s, f, s, f], 2);
    c.linear_attention =
        Some(LinearAttentionConfig { key_heads: 2, value_heads: 2, key_dim: 8, value_dim: 8, conv_kernel: 4, kind: Default::default() });
    assert!(c.validate().unwrap_err().to_string().contains("softmax attention"));
}

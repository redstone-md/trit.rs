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
    c.linear_attention = Some(LinearAttentionConfig {
        key_heads: 2,
        value_heads: 2,
        key_dim: 8,
        value_dim: 8,
        conv_kernel: 4,
        kind: Default::default(),
        gate_lower_bound: None,
        sigmoid_gate: false,
    });
    assert!(c.validate().unwrap_err().to_string().contains("softmax attention"));
}

/// The size estimate the memory check relies on is what [`crate::models::KvCache`]
/// allocates: MLA layers keep one store (their rows are their values) plus
/// the f32 DSA indexer keys of the layers that compute indices.
#[test]
fn cache_estimates_match_the_allocation() {
    use crate::models::{IndexerConfig, KvCache, LinearKind, MlaConfig};
    let mla = MlaConfig { q_lora_rank: 0, kv_lora_rank: 8, qk_nope_head_dim: 4, qk_rope_head_dim: 4, v_head_dim: 4 };
    let mut configs = vec![TransformerConfig::new(20, 32, 2, 2, 2, 64), crate::testing::tiny_hybrid_config(20, 64)];
    let mut c = TransformerConfig::new(20, 32, 3, 2, 2, 64);
    c.mla = Some(mla);
    configs.push(c.clone());
    (c.indexer, c.indexer_types) = (Some(IndexerConfig { heads: 2, head_dim: 6, topk: 4, pool: 1 }), Some(vec![true, false, true]));
    configs.push(c);
    // Kimi Linear: MLA layers between Kimi Delta Attention layers.
    let mut kimi = crate::testing::tiny_hybrid_config(20, 64);
    kimi.mla = Some(mla);
    kimi.linear_attention.as_mut().expect("hybrid").kind = LinearKind::Kda;
    configs.push(kimi);
    for c in configs {
        for (dtype, checkpoints) in [(DType::F32, 1), (DType::F16, 3)] {
            let mut cache = KvCache::new(&c, 2, 10, dtype).unwrap();
            cache.set_max_checkpoints(checkpoints);
            assert_eq!(cache.memory_bytes() as u64, c.kv_cache_bytes(2, 10, dtype, checkpoints), "{c:?}");
        }
    }
}

/// Zero, odd or absurd MLA widths (the latter what an unchecked subtraction
/// used to wrap into) fail validation before any rotary table is built.
#[test]
fn invalid_mla_widths_are_rejected() {
    let mut c = TransformerConfig::new(10, 64, 1, 4, 4, 16);
    let ok = MlaConfig { q_lora_rank: 8, kv_lora_rank: 16, qk_nope_head_dim: 8, qk_rope_head_dim: 4, v_head_dim: 8 };
    c.mla = Some(ok);
    c.validate().unwrap();
    for bad in [
        MlaConfig { kv_lora_rank: 0, ..ok },
        MlaConfig { v_head_dim: 0, ..ok },
        MlaConfig { qk_rope_head_dim: 0, ..ok },
        MlaConfig { qk_rope_head_dim: 3, ..ok },
        MlaConfig { qk_rope_head_dim: usize::MAX - 447, ..ok },
        MlaConfig { qk_nope_head_dim: usize::MAX - 447, ..ok },
    ] {
        c.mla = Some(bad);
        assert!(c.validate().is_err(), "{bad:?} accepted");
    }
}

/// `max_seq_len` sizes the rotary tables built up front and `num_layers` the
/// per-layer scans of the build: zero, or more than the supported maximum, is
/// a config error before anything is allocated or built.
#[test]
fn max_seq_len_and_num_layers_are_bounded() {
    let base = TransformerConfig::new(10, 64, 1, 4, 4, TransformerConfig::MAX_SEQ_LEN);
    base.validate().unwrap();
    TransformerConfig { num_layers: TransformerConfig::MAX_LAYERS, ..base.clone() }.validate().unwrap();
    let rejected = |c: TransformerConfig, needle: String| {
        assert!(c.validate().unwrap_err().to_string().contains(&needle), "{needle}");
        assert!(crate::models::Transformer::new(c).is_err(), "{needle}");
    };
    let out_of_range = |max: usize| [0, max + 1, 1 << 40, usize::MAX];
    for value in out_of_range(TransformerConfig::MAX_SEQ_LEN) {
        rejected(TransformerConfig { max_seq_len: value, ..base.clone() }, format!("max_seq_len {value} "));
    }
    for value in out_of_range(TransformerConfig::MAX_LAYERS) {
        rejected(TransformerConfig { num_layers: value, ..base.clone() }, format!("num_layers {value} "));
    }
}

/// Sub-norms count as parameters; no code applies them inside experts, MLA or
/// linear attention.
#[test]
fn sub_norms_need_softmax_attention_and_dense_mlps() {
    use crate::models::MoeConfig;
    let plain = TransformerConfig::new(20, 32, 2, 4, 2, 64);
    let c = TransformerConfig { sub_norms: true, ..plain.clone() };
    c.validate().unwrap();
    assert_eq!(c.num_params(), plain.num_params() + 2 * (plain.q_dim() + plain.intermediate_size));
    assert_eq!(crate::nn::Module::num_parameters(&crate::models::Transformer::new(c.clone()).unwrap()), c.num_params());
    let mla = MlaConfig { q_lora_rank: 0, kv_lora_rank: 8, qk_nope_head_dim: 4, qk_rope_head_dim: 4, v_head_dim: 4 };
    let moe = MoeConfig { num_experts: 4, experts_per_token: 2, expert_intermediate_size: 16, ..MoeConfig::DEFAULTS };
    let hybrid = crate::testing::tiny_hybrid_config(20, 64);
    for bad in [
        TransformerConfig { mla: Some(mla), ..c.clone() },
        TransformerConfig { moe: Some(moe), ..c.clone() },
        TransformerConfig { sub_norms: true, ..hybrid },
    ] {
        assert!(bad.validate().unwrap_err().to_string().contains("sub-norms"), "{bad:?}");
    }
}

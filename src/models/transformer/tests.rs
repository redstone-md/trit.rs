use super::*;
use crate::models::config::{LinearAttentionConfig, LinearKind};
use crate::models::kv_cache::LayerState;
use crate::nn::{LoraConfig, ParamKind};
use crate::tensor::no_grad;

fn tiny() -> TransformerConfig {
    let mut c = TransformerConfig::new(17, 16, 2, 4, 2, 32);
    c.intermediate_size = 24;
    c
}

/// Maple-like: experts, sliding window and NoPE layers, partial RoPE, clamp.
fn tiny_moe() -> TransformerConfig {
    let mut c = TransformerConfig::new(17, 32, 3, 4, 2, 32);
    c.moe = Some(super::super::MoeConfig {
        num_experts: 6,
        experts_per_token: 2,
        expert_intermediate_size: 16,
        normalize_weights: true,
        ..super::super::MoeConfig::DEFAULTS
    });
    (c.layer_types, c.sliding_window) = (vec![LayerAttention::Sliding, LayerAttention::Sliding, LayerAttention::Full], Some(3));
    (c.nope_full_attention, c.rotary_fraction, c.qk_norm, c.mlp_clamp) = (true, 0.5, true, Some(0.05));
    c
}

/// Qwen3.5-like hybrid: delta-rule layers of `kind`, gated full attention.
fn tiny_hybrid(kind: LinearKind) -> TransformerConfig {
    let mut c = TransformerConfig::new(17, 32, 4, 4, 2, 32);
    c.head_dim = 16;
    c.layer_types = vec![LayerAttention::Linear, LayerAttention::Linear, LayerAttention::Full, LayerAttention::Linear];
    c.linear_attention = Some(LinearAttentionConfig {
        key_heads: 2,
        value_heads: 4,
        key_dim: 8,
        value_dim: 6,
        conv_kernel: 4,
        kind,
        gate_lower_bound: None,
        sigmoid_gate: false,
    });
    (c.attn_output_gate, c.qk_norm, c.rotary_fraction) = (true, true, 0.5);
    c
}

const KINDS: [LinearKind; 2] = [LinearKind::GatedDeltaNet, LinearKind::Kda];

/// The layers of a pass reuse each other's activation buffers (NaN in
/// tests when recycled): a pass computes bit for bit what it does with new ones.
#[test]
fn recycled_buffers_leave_every_pass_unchanged() {
    for cfg in [tiny(), tiny_moe(), tiny_hybrid(LinearKind::GatedDeltaNet)] {
        crate::rng::manual_seed(31);
        let m = Transformer::new(cfg).unwrap();
        let ids = [1u32, 5, 9, 3, 7, 2, 11, 4];
        let passes = || {
            no_grad(|| {
                let mut cache = m.new_cache(1, 16, DType::F16).unwrap();
                let mut logits = m.forward(&Tokens::single(&ids[..6]), Some(&mut cache)).to_vec();
                logits.extend(m.forward(&Tokens::single(&ids[6..]), Some(&mut cache)).to_vec());
                logits.extend(m.forward(&Tokens::single(&ids), None).to_vec());
                logits
            })
        };
        let fresh = crate::kernels::buffers::unrecycled(passes);
        assert!(fresh.iter().all(|v| v.is_finite()));
        assert_eq!(passes().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), fresh.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    }
}

#[test]
fn hybrid_cache_matches_full_forward_and_rewinds_to_checkpoints() {
    for kind in KINDS {
        hybrid_cache_matches_full_forward(kind);
    }
}

fn hybrid_cache_matches_full_forward(kind: LinearKind) {
    crate::rng::manual_seed(17);
    let m = Transformer::new(tiny_hybrid(kind)).unwrap();
    let ids = [1u32, 5, 9, 3, 7, 2, 11, 4, 6];
    no_grad(|| {
        let full = m.forward(&Tokens::single(&ids), None);
        let mut cache = m.new_cache(1, 16, DType::F32).unwrap();
        let first = m.forward(&Tokens::single(&ids[..5]), Some(&mut cache));
        assert!(first.allclose(&full.narrow(1, 0, 5), 1e-4, 1e-4));
        cache.checkpoint();
        for (i, &t) in ids[5..].iter().enumerate() {
            let step = m.forward(&Tokens::single(&[t]), Some(&mut cache));
            assert!(step.allclose(&full.narrow(1, 5 + i, 1), 1e-4, 1e-4), "position {}", 5 + i);
        }
        // Recurrent state can only go back to the checkpoint (5), not to 7.
        assert_eq!(cache.truncate(7), 5);
        let again = m.forward(&Tokens::single(&ids[5..]), Some(&mut cache));
        assert!(again.allclose(&full.narrow(1, 5, 4), 1e-4, 1e-4));
        // Before the checkpoint everything restarts.
        assert_eq!(cache.truncate(3), 0);
        assert!(cache.is_empty());
    });
}

/// Recurrent states (convolution history and every head's matrix) of a cache.
fn linear_states(cache: &mut KvCache, cfg: &TransformerConfig) -> Vec<Vec<f32>> {
    let heads = cfg.linear_attention.unwrap().value_heads;
    (0..cfg.num_layers)
        .filter_map(|i| match cache.layer_mut(i) {
            LayerState::Linear(s) => Some(s.conv.iter().chain((0..heads).flat_map(|h| s.recurrent(0, h))).copied().collect()),
            LayerState::Attention(_) | LayerState::Shared(_) => None,
        })
        .collect()
}

#[test]
fn hybrid_speculation_rewinds_exactly() {
    for kind in KINDS {
        hybrid_speculation_rewinds(kind);
    }
}

fn hybrid_speculation_rewinds(kind: LinearKind) {
    crate::rng::manual_seed(19);
    let cfg = tiny_hybrid(kind);
    let m = Transformer::new(cfg.clone()).unwrap();
    let (prefix, guesses, next) = ([1u32, 5, 9, 3, 7], [2u32, 11, 4, 6, 8, 13], 10u32);
    no_grad(|| {
        for keep in 0..=guesses.len() {
            let mut fresh = m.new_cache(1, 32, DType::F32).unwrap();
            m.forward(&Tokens::single(&prefix), Some(&mut fresh));
            if keep > 0 {
                m.forward(&Tokens::single(&guesses[..keep]), Some(&mut fresh));
            }
            let want = linear_states(&mut fresh, &cfg);
            let want_next = m.forward(&Tokens::single(&[next]), Some(&mut fresh));
            // One pass over all guesses (verification) or one pass per guess (drafting).
            for per_token in [false, true] {
                let mut cache = m.new_cache(1, 32, DType::F32).unwrap();
                m.forward(&Tokens::single(&prefix), Some(&mut cache));
                cache.checkpoint();
                // A rewound speculation leaves the state of a fresh run, every time.
                for _ in 0..2 {
                    cache.speculate();
                    if per_token {
                        for &t in &guesses {
                            m.forward(&Tokens::single(&[t]), Some(&mut cache));
                        }
                    } else {
                        m.forward(&Tokens::single(&guesses), Some(&mut cache));
                    }
                    assert_eq!(cache.truncate(prefix.len() + keep), prefix.len() + keep);
                    assert_eq!(linear_states(&mut cache, &cfg), want, "keep {keep}, per token {per_token}");
                    if keep < guesses.len() {
                        assert_eq!(cache.truncate(prefix.len()), prefix.len(), "back to the checkpoint");
                    }
                    if keep > 0 && keep < guesses.len() {
                        m.forward(&Tokens::single(&guesses[..keep]), Some(&mut cache));
                    }
                }
                let got = m.forward(&Tokens::single(&[next]), Some(&mut cache));
                assert_eq!(got.to_vec(), want_next.to_vec(), "keep {keep}, per token {per_token}");
            }
        }
    });
}

#[test]
fn moe_cache_matches_full_forward() {
    crate::rng::manual_seed(13);
    let m = Transformer::new(tiny_moe()).unwrap();
    let ids = [1u32, 5, 9, 3, 7, 2, 11, 4];
    no_grad(|| {
        let full = m.forward(&Tokens::single(&ids), None);
        let mut cache = m.new_cache(1, 16, DType::F32).unwrap();
        let first = m.forward(&Tokens::single(&ids[..5]), Some(&mut cache));
        assert!(first.allclose(&full.narrow(1, 0, 5), 1e-4, 1e-4));
        for (i, &t) in ids[5..].iter().enumerate() {
            let step = m.forward(&Tokens::single(&[t]), Some(&mut cache));
            assert!(step.allclose(&full.narrow(1, 5 + i, 1), 1e-4, 1e-4), "position {}", 5 + i);
        }
    });
    let names: Vec<String> = m.named_parameters().into_iter().map(|(n, _)| n).collect();
    assert!(names.contains(&"layers.0.mlp.gate.weight".to_string()));
    assert!(names.contains(&"layers.2.mlp.experts.5.down_proj.weight".to_string()));
}

#[test]
fn parameter_names_follow_llama_layout() {
    let m = Transformer::new(tiny()).unwrap();
    let params = m.named_params();
    let names: Vec<&str> = params.iter().map(|p| p.name.as_str()).collect();
    assert!(names.contains(&"embed_tokens.weight"));
    assert!(names.contains(&"layers.1.self_attn.k_proj.weight"));
    assert!(names.contains(&"layers.0.mlp.down_proj.weight"));
    assert!(names.contains(&"norm.weight"));
    let ternary = params.iter().filter(|p| p.kind == ParamKind::Ternary).count();
    assert_eq!(ternary, 2 * 7);
    assert_eq!(m.num_parameters(), m.config().num_params());
}

#[test]
fn kv_cache_matches_full_forward() {
    crate::rng::manual_seed(3);
    let m = Transformer::new(tiny()).unwrap();
    let ids = [1u32, 5, 9, 3, 7, 2];
    no_grad(|| {
        let full = m.forward(&Tokens::single(&ids), None);
        for (dtype, tol) in [(DType::F32, 1e-4), (DType::F16, 1e-2), (DType::BF16, 5e-2)] {
            let mut cache = m.new_cache(1, 16, dtype).unwrap();
            let first = m.forward(&Tokens::single(&ids[..4]), Some(&mut cache));
            assert!(first.allclose(&full.narrow(1, 0, 4), tol, tol), "{dtype}");
            for (i, &t) in ids[4..].iter().enumerate() {
                let step = m.forward(&Tokens::single(&[t]), Some(&mut cache));
                assert!(step.allclose(&full.narrow(1, 4 + i, 1), tol, tol), "{dtype}");
            }
            assert_eq!(cache.len(), 6);
        }
        assert!(m.new_cache(1, 16, DType::Ternary2).is_err());
    });
}

#[test]
fn loss_backward_reaches_all_params() {
    let m = Transformer::new(tiny()).unwrap();
    let batch = Batch::from_windows(&[vec![1, 2, 3, 4, 5], vec![6, 7, 8, 9, 10]]);
    let loss = m.loss(&batch);
    assert!((loss.item() - (17f32).ln()).abs() < 0.5);
    loss.backward();
    for (name, p) in m.named_parameters() {
        assert!(p.grad().is_some(), "{name} has no gradient");
    }
}

#[test]
fn lora_config_wraps_targets_and_untied_head() {
    let mut c = tiny();
    c.tie_embeddings = false;
    c.lora = Some(LoraConfig { rank: 2, alpha: 4.0, targets: vec!["q_proj".into(), "v_proj".into()], layers: None });
    let m = Transformer::new(c).unwrap();
    let names = m.parameter_names();
    assert!(names.contains(&"layers.0.self_attn.q_proj.lora_a".to_string()));
    assert!(names.contains(&"layers.0.self_attn.q_proj.weight".to_string()));
    assert!(!names.contains(&"layers.0.self_attn.k_proj.lora_a".to_string()));
    assert!(names.contains(&"lm_head.weight".to_string()));
}

/// Names of the operations recorded in the autograd graph of `root`, sorted.
fn recorded_ops(root: &Tensor) -> Vec<&'static str> {
    let (mut ops, mut seen, mut stack) = (Vec::new(), std::collections::HashSet::new(), vec![root.clone()]);
    while let Some(t) = stack.pop() {
        if let Some(node) = t.node().filter(|_| seen.insert(t.id())) {
            ops.push(node.op.name());
            stack.extend(node.inputs.iter().cloned());
        }
    }
    ops.sort_unstable();
    ops
}

#[test]
fn adapters_on_upper_layers_record_no_graph_below_them() {
    // `layers` decoder layers with adapters on `range` (all projections) and a frozen base.
    let model = |layers: usize, range: Option<&str>| {
        let mut c = tiny();
        c.num_layers = layers;
        c.lora = Some(LoraConfig { rank: 2, alpha: 4.0, targets: Vec::new(), layers: range.map(|r| r.parse().unwrap()) });
        let m = Transformer::new(c).unwrap();
        m.freeze_except(&LoraConfig::is_adapter_param);
        m
    };
    let batch = Batch::from_windows(&[vec![1, 2, 3, 4, 5], vec![6, 7, 8, 9, 10]]);
    let graph = |m: &Transformer| recorded_ops(&m.loss(&batch));
    // The lower layers of a model adapted from layer `f` on add nothing to
    // the graph of a model made of its upper layers alone.
    assert_eq!(graph(&model(4, Some("2.."))), graph(&model(2, None)));
    assert_eq!(graph(&model(4, Some("3.."))), graph(&model(1, None)));
    assert!(graph(&model(4, None)).len() > graph(&model(2, None)).len());

    let m = model(4, Some("2.."));
    let names = m.parameter_names();
    assert!(!names.iter().any(|n| n.starts_with("layers.1.") && LoraConfig::is_adapter_param(n)));
    assert!(names.contains(&"layers.2.mlp.down_proj.lora_a".to_string()));
    m.loss(&batch).backward();
    let trainable = m.trainable_parameters();
    assert_eq!(trainable.len(), 2 * 7 * 2, "two adapted layers of seven projections");
    for (name, p) in trainable {
        let g = p.grad().unwrap_or_else(|| panic!("{name} has no gradient")).to_vec();
        // `B` starts at zero, so only it gets a non-zero gradient at first.
        assert!(name.ends_with("lora_a") || g.iter().any(|&v| v != 0.0), "{name}");
    }
}

#[test]
fn base_fingerprint_leaves_out_adapters_and_optional_parts() {
    use crate::io::{Checkpoint, SourceBuilder};
    crate::rng::manual_seed(21);
    let dir = crate::testing::TempDir::new("base-fingerprint");
    let path = dir.file("base.safetensors");
    let plain = Transformer::new(tiny()).unwrap();
    Checkpoint::save(&path, &plain, None, 0, None).unwrap();
    let base = Checkpoint::open(&path).unwrap();
    let lora = LoraConfig { rank: 2, alpha: 4.0, targets: Vec::new(), layers: None };
    let adapted =
        Transformer::build(TransformerConfig { lora: Some(lora), ..tiny() }, &mut SourceBuilder::new(&base).init_missing_adapters(true))
            .unwrap();
    assert_eq!(adapted.base_fingerprint(), plain.base_fingerprint());
    assert_ne!(adapted.fingerprint(), plain.fingerprint());

    // Training the adapters changes the model, not its base.
    let fresh = adapted.fingerprint();
    for (_, t) in adapted.named_parameters().into_iter().filter(|(n, _)| LoraConfig::is_adapter_param(n)) {
        t.copy_(&Tensor::randn(t.dims().to_vec())).unwrap();
    }
    assert_ne!(adapted.fingerprint(), fresh);
    assert_eq!(adapted.base_fingerprint(), plain.base_fingerprint());

    // A prediction head is optional; other weights make another base.
    let with_head = Transformer::build(tiny(), &mut SourceBuilder::new(&base)).unwrap().with_mtp(1, &mut InitBuilder).unwrap();
    assert_ne!(with_head.fingerprint(), plain.fingerprint());
    assert_eq!(with_head.base_fingerprint(), plain.base_fingerprint());
    assert_ne!(Transformer::new(tiny()).unwrap().base_fingerprint(), plain.base_fingerprint());

    // So is a vision tower.
    let vlm = Transformer::new(crate::testing::tiny_vision_config(false)).unwrap();
    let path = dir.file("vlm.safetensors");
    Checkpoint::save(&path, &vlm, None, 0, None).unwrap();
    let text_cfg = TransformerConfig { vision: None, ..vlm.config().clone() };
    let text = Transformer::build(text_cfg, &mut SourceBuilder::new(&Checkpoint::open(&path).unwrap())).unwrap();
    assert!(text.vision().is_none());
    assert_ne!(text.fingerprint(), vlm.fingerprint());
    assert_eq!(text.base_fingerprint(), vlm.base_fingerprint());
}

/// Inside `with_adapters_off` an adapted model computes what its base
/// without adapters does and shares its cache key; after it (also when the
/// closure panics) it is the adapted model again.
#[test]
fn adapters_switch_off_across_the_model_and_its_cache_key() {
    use crate::io::{Checkpoint, SourceBuilder};
    crate::rng::manual_seed(23);
    let dir = crate::testing::TempDir::new("adapter-switch");
    let path = dir.file("base.safetensors");
    let plain = Transformer::new(tiny()).unwrap();
    Checkpoint::save(&path, &plain, None, 0, None).unwrap();
    let lora = LoraConfig { rank: 2, alpha: 4.0, targets: Vec::new(), layers: None };
    let config = TransformerConfig { lora: Some(lora), ..tiny() };
    let mut model =
        Transformer::build(config, &mut SourceBuilder::new(&Checkpoint::open(&path).unwrap()).init_missing_adapters(true)).unwrap();
    for (_, t) in model.named_parameters().into_iter().filter(|(n, _)| n.ends_with("lora_b")) {
        t.copy_(&Tensor::randn(t.dims().to_vec())).unwrap();
    }
    let ids = [1u32, 5, 9, 3, 7, 2];
    // Logits of one pass and of decoding through a cache, as bit patterns.
    let outputs = |m: &Transformer| {
        no_grad(|| {
            let mut cache = m.new_cache(1, ids.len(), DType::F32).unwrap();
            let decoded: Vec<u32> =
                ids.iter().flat_map(|&id| m.forward(&Tokens::single(&[id]), Some(&mut cache)).to_vec()).map(f32::to_bits).collect();
            (m.forward(&Tokens::single(&ids), None).to_vec().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), decoded)
        })
    };
    let (adapted, fingerprint) = (outputs(&model), model.fingerprint());
    assert_ne!(adapted.0, outputs(&plain).0, "the adapters change the model");
    assert_ne!(fingerprint, plain.fingerprint());
    let off = model.with_adapters_off(|m| {
        assert!(!m.adapters_enabled());
        (outputs(m), m.fingerprint())
    });
    assert_eq!(off, (outputs(&plain), plain.fingerprint()));
    assert!(model.adapters_enabled());
    assert_eq!((outputs(&model), model.fingerprint()), (adapted.clone(), fingerprint));
    // Back on also when the closure panics.
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| model.with_adapters_off(|_| panic!("in the closure"))));
    assert!(panicked.is_err());
    assert!(model.adapters_enabled());
    assert_eq!((outputs(&model), model.fingerprint()), (adapted, fingerprint));
}

#[test]
fn base_fingerprint_follows_the_values_the_weights_compute_with() {
    use crate::dtype::DType;
    use crate::io::{export_trit, load_model, Checkpoint, ExportOptions, LoadOptions};
    crate::rng::manual_seed(22);
    let dir = crate::testing::TempDir::new("base-fingerprint-values");
    // MLP weights large enough for their absmean scales to be summed in parallel.
    let mut cfg = TransformerConfig::new(64, 128, 1, 4, 2, 32);
    (cfg.intermediate_size, cfg.tie_embeddings) = (256, false);
    let path = dir.file("latent.safetensors");
    Checkpoint::save(&path, &Transformer::new(cfg).unwrap(), None, 0, None).unwrap();
    let load = |path: &std::path::Path| load_model(path, &LoadOptions::default()).unwrap().model;
    let latent = load(&path);
    let on_threads = |n| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(|| latent.base_fingerprint());
    let base = on_threads(1);
    assert_eq!(on_threads(3), base);
    let export = |model: &Transformer, name: &str, opts: ExportOptions| {
        export_trit(dir.file(name), model, None, &opts).unwrap();
        load(&dir.file(name))
    };
    let f32_dense = ExportOptions { dense_dtype: DType::F32, ..Default::default() };

    // Packed as the forward pass quantises them, with the dense values kept,
    // the weights compute what the latent ones do, however stored.
    let packed = export(&latent, "f32.trit", f32_dense.clone());
    assert_ne!(packed.fingerprint(), latent.fingerprint());
    assert_eq!(packed.base_fingerprint(), base);
    // So do 16-bit values widened to f32.
    let half = export(&latent, "f16.trit", ExportOptions::default());
    assert_eq!(export(&half, "widened.trit", f32_dense).base_fingerprint(), half.base_fingerprint());
    // Rounding to f16, or to 8 bits, changes them.
    assert_ne!(half.base_fingerprint(), base);
    let q8 = ExportOptions { head_dtype: Some(DType::Q8), ..Default::default() };
    assert_ne!(export(&half, "q8.trit", q8).base_fingerprint(), half.base_fingerprint());
}

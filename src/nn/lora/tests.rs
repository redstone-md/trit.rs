use super::*;
use crate::nn::{project_all, switch_adapters, BitLinear, RotatedProjection, Rotation};
use crate::tensor::no_grad;

#[test]
fn fresh_adapter_is_identity_and_trains() {
    crate::rng::manual_seed(1);
    let base = BitLinear::new(6, 4, false);
    let x = Tensor::randn([2, 6]);
    let reference = base.forward(&x);
    let lora = LoRA::new(Box::new(base), 2, 4.0);
    assert!(lora.forward(&x).allclose(&reference, 1e-6, 1e-6));

    let names = lora.parameter_names();
    assert_eq!(names, vec!["lora_a", "lora_b", "weight"]);
    lora.freeze_except(&LoraConfig::is_adapter_param);
    assert_eq!(lora.num_trainable_parameters(), 2 * 6 + 4 * 2);

    lora.forward(&x).sum().backward();
    assert!(lora.named_parameters()[1].1.grad().is_some());
    assert!(lora.base.parameters()[0].grad().is_none());
}

/// Bit patterns of the values of `t`.
fn bits(t: &Tensor) -> Vec<u32> {
    t.to_vec().iter().map(|v| v.to_bits()).collect()
}

#[test]
fn adapted_siblings_fuse_their_bases_exactly() {
    crate::rng::manual_seed(7);
    let packed = |out: usize| -> Box<dyn Projection> { Box::new(BitLinear::new(32, out, true).pack().unwrap()) };
    let adapt = |base: Box<dyn Projection>| {
        let lora = LoRA::new(base, 4, 8.0);
        let b = &lora.named_parameters()[1].1;
        b.copy_(&Tensor::randn(b.dims().to_vec())).unwrap();
        lora
    };
    let x = Tensor::randn([3, 32]);
    let (q, k, v) = (adapt(packed(16)), packed(8), adapt(packed(8)));
    let fused = project_all(&x, [&q, &*k, &v]);
    // Without autograd the updates run in their own kernel, to the same values.
    let inference = crate::tensor::no_grad(|| project_all(&x, [&q, &*k, &v]));
    for ((y, p), z) in fused.iter().zip([&q as &dyn Projection, &*k, &v]).zip(&inference) {
        assert_eq!(bits(y), bits(&p.forward(&x)));
        assert_eq!(bits(y), bits(z));
    }
    assert!(fused[0].requires_grad() && !inference[0].requires_grad());

    // Rotated inputs: the rotation is shared, then the bases are fused.
    let signs = Tensor::from_vec((0..32).map(|i| if i % 3 == 0 { -1.0 } else { 1.0 }).collect(), [32]);
    let rotate = |p: LoRA| RotatedProjection::new(Rotation::new(8, signs.clone()).unwrap(), Box::new(p));
    let (gate, up) = (rotate(adapt(packed(24))), rotate(adapt(packed(24))));
    let [g, u] = project_all(&x, [&gate, &up]);
    assert_eq!((bits(&g), bits(&u)), (bits(&gate.forward(&x)), bits(&up.forward(&x))));
}

/// Switched off, an adapter is its base in every hook: its output, the
/// fused pass of packed siblings and that of rotated ones; switched on
/// again, it is the adapter it was.
#[test]
fn switched_off_adapters_compute_their_base_exactly() {
    crate::rng::manual_seed(8);
    let packed = |out: usize| -> Box<dyn Projection> { Box::new(BitLinear::new(32, out, true).pack().unwrap()) };
    let adapt = |base: Box<dyn Projection>| {
        let lora = LoRA::new(base, 4, 8.0);
        let b = &lora.named_parameters()[1].1;
        b.copy_(&Tensor::randn(b.dims().to_vec())).unwrap();
        lora
    };
    let x = Tensor::randn([3, 32]);
    let (q, k, v) = (adapt(packed(16)), packed(8), adapt(packed(8)));
    let on = no_grad(|| project_all(&x, [&q, &*k, &v]).map(|y| bits(&y)));
    assert_ne!(on[0], bits(&q.base().forward(&x)), "the adapter changes its base");
    for lora in [&q, &v] {
        switch_adapters(lora, false);
        assert!(!lora.is_enabled() && lora.low_rank().is_none());
        let (own, base) = (lora.packed_int8().unwrap(), lora.base().packed_int8().unwrap());
        assert!(Arc::ptr_eq(own.0, base.0) && own.1 == base.1, "fused as its base");
        assert_eq!(bits(&lora.forward(&x)), bits(&lora.base().forward(&x)));
    }
    let off = no_grad(|| project_all(&x, [&q, &*k, &v]).map(|y| bits(&y)));
    let bases = no_grad(|| project_all(&x, [q.base(), &*k, v.base()]).map(|y| bits(&y)));
    assert_eq!(off, bases);

    // Rotated: the walk reaches the adapters through the rotation.
    let signs = Tensor::from_vec((0..32).map(|i| if i % 3 == 0 { -1.0 } else { 1.0 }).collect(), [32]);
    let rotation = || Rotation::new(8, signs.clone()).unwrap();
    // The same packed bases, bare and adapted.
    let seeded = |seed: u64| {
        crate::rng::manual_seed(seed);
        packed(24)
    };
    let bare = [9, 10].map(|seed| RotatedProjection::new(rotation(), seeded(seed)));
    let base_out = no_grad(|| project_all(&x, [&bare[0], &bare[1]]).map(|y| bits(&y)));
    let rotate = |p: LoRA| RotatedProjection::new(rotation(), Box::new(p));
    let (gate, up) = (rotate(adapt(seeded(9))), rotate(adapt(seeded(10))));
    let adapted = no_grad(|| project_all(&x, [&gate, &up]).map(|y| bits(&y)));
    assert_ne!(adapted, base_out);
    switch_adapters(&gate, false);
    switch_adapters(&up, false);
    assert_eq!(no_grad(|| project_all(&x, [&gate, &up]).map(|y| bits(&y))), base_out);
    assert_eq!(bits(&gate.forward(&x)), base_out[0]);

    // Back on, they are the adapters they were.
    for p in [&q as &dyn Module, &v, &gate, &up] {
        switch_adapters(p, true);
    }
    assert_eq!(no_grad(|| project_all(&x, [&q, &*k, &v]).map(|y| bits(&y))), on);
    assert_eq!(no_grad(|| project_all(&x, [&gate, &up]).map(|y| bits(&y))), adapted);
}

#[test]
fn target_matching() {
    let cfg = LoraConfig { rank: 4, alpha: 8.0, targets: vec!["q_proj".into()], layers: None };
    assert!(cfg.applies_to("layers.0.self_attn.q_proj"));
    assert!(!cfg.applies_to("layers.0.self_attn.k_proj"));
    assert_eq!(cfg.scale(), 2.0);
    assert_eq!(cfg.first_layer(), 0);
}

#[test]
fn layer_ranges_select_decoder_layers() {
    let cfg = LoraConfig { layers: Some("2..4".parse().unwrap()), targets: Vec::new(), ..LoraConfig::default() };
    assert!(cfg.applies_to("layers.2.self_attn.q_proj") && cfg.applies_to("layers.3.mlp.down_proj"));
    assert!(!cfg.applies_to("layers.1.self_attn.q_proj") && !cfg.applies_to("layers.4.self_attn.q_proj"));
    assert!(!cfg.applies_to("lm_head") && !cfg.applies_to("mtp.layers.2.self_attn.q_proj"));
    assert_eq!(cfg.first_layer(), 2);

    for (text, start, end, shown) in
        [("14..", 14, None, "14.."), ("..8", 0, Some(8), "0..8"), ("4..12", 4, Some(12), "4..12"), (" 3 ", 3, Some(4), "3")]
    {
        let range: LayerRange = text.parse().unwrap();
        assert_eq!((range.start, range.end, range.to_string().as_str()), (start, end, shown), "{text}");
        assert_eq!(shown.parse::<LayerRange>().unwrap(), range);
    }
    let huge = usize::MAX.to_string();
    for bad in ["", "x", "4..2", "3..3", "1..2..3", "-1..", &huge, "18446744073709551616.."] {
        assert!(bad.parse::<LayerRange>().is_err(), "{bad}");
    }
    // A single layer needs an exclusive end past it; an open range does not.
    let err = huge.parse::<LayerRange>().unwrap_err().to_string();
    assert!(err.contains("out of range"), "{err}");
    assert_eq!(format!("{huge}..").parse::<LayerRange>().unwrap(), LayerRange { start: usize::MAX, end: None });
}

#[test]
fn layer_range_round_trips_through_config_json() {
    let cfg = LoraConfig { layers: Some("14..".parse().unwrap()), ..LoraConfig::default() };
    let json = serde_json::to_string(&cfg).unwrap();
    assert!(json.contains(r#""layers":"14..""#), "{json}");
    assert_eq!(serde_json::from_str::<LoraConfig>(&json).unwrap(), cfg);
    // Configs written before layer ranges existed, and those without one, have no such key.
    let all: LoraConfig = serde_json::from_str(r#"{"rank":8,"alpha":16.0,"targets":["q_proj"]}"#).unwrap();
    assert_eq!(all.layers, None);
    assert!(!serde_json::to_string(&all).unwrap().contains("layers"));
    for bad in ["9..1", "18446744073709551615"] {
        assert!(serde_json::from_str::<LoraConfig>(&format!(r#"{{"rank":8,"alpha":16.0,"layers":"{bad}"}}"#)).is_err(), "{bad}");
    }
}

#[test]
fn settings_need_a_rank_and_a_finite_alpha() {
    let cfg = |rank, alpha| LoraConfig { rank, alpha, ..LoraConfig::default() };
    cfg(1, -8.0).validate().unwrap();
    let err = cfg(0, 16.0).validate().unwrap_err().to_string();
    assert!(err.contains("LoRA settings of rank 0; an adapter has rank 1 or more"), "{err}");
    cfg(LoraConfig::MAX_RANK, 16.0).validate().unwrap();
    for rank in [LoraConfig::MAX_RANK + 1, usize::MAX] {
        let err = cfg(rank, 16.0).validate().unwrap_err().to_string();
        assert!(err.contains(&format!("LoRA settings of rank {rank}; the rank is at most 65536")), "{err}");
    }
    for alpha in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let err = cfg(8, alpha).validate().unwrap_err().to_string();
        assert!(err.contains(&format!("LoRA settings with alpha {alpha}; alpha must be a finite number")), "{err}");
    }
}

#[test]
fn unknown_targets_are_reported() {
    let paths = ["layers.0.self_attn.q_proj", "layers.0.self_attn.k_proj", "layers.1.self_attn.q_proj"].map(String::from);
    let cfg = |targets: &[&str]| LoraConfig { rank: 4, alpha: 8.0, targets: targets.iter().map(|t| t.to_string()).collect(), layers: None };
    assert!(cfg(&["q_proj", "layers.0.self_attn.k_proj"]).check_targets(&paths).is_ok());
    assert!(cfg(&[]).check_targets(&paths).is_ok());
    let err = cfg(&["q_proj", "foo", " k_proj"]).check_targets(&paths).unwrap_err().to_string();
    assert!(err.contains(r#"["foo", " k_proj"]"#) && err.ends_with("projections are: q_proj, k_proj"), "{err}");

    // Only projections in the layer range count: the head and a layer
    // outside it would silently stay unadapted.
    let paths = ["layers.0.self_attn.k_proj", "layers.1.self_attn.q_proj", "lm_head"].map(String::from);
    let ranged = |targets: &[&str]| LoraConfig { layers: Some("1..".parse().unwrap()), ..cfg(targets) };
    assert!(ranged(&["q_proj"]).check_targets(&paths).is_ok());
    for target in ["lm_head", "k_proj"] {
        let err = ranged(&["q_proj", target]).check_targets(&paths).unwrap_err().to_string();
        assert!(
            err.contains(&format!(r#"["{target}"] match no projection of this model in layers 1..; its projections are: q_proj"#)),
            "{err}"
        );
    }
}

#[test]
fn same_adapters_ignores_target_order() {
    let cfg =
        |rank, alpha, targets: &[&str]| LoraConfig { rank, alpha, targets: targets.iter().map(|t| t.to_string()).collect(), layers: None };
    assert!(cfg(8, 16.0, &["q_proj", "v_proj"]).same_adapters(&cfg(8, 16.0, &["v_proj", "q_proj"])));
    assert!(!cfg(8, 16.0, &["q_proj", "v_proj"]).same_adapters(&cfg(8, 16.0, &["o_proj"])));
    assert!(!cfg(8, 16.0, &["q_proj"]).same_adapters(&cfg(4, 16.0, &["q_proj"])));
    assert!(!cfg(8, 16.0, &["q_proj"]).same_adapters(&cfg(8, 8.0, &["q_proj"])));
    let upper = LoraConfig { layers: Some("2..".parse().unwrap()), ..cfg(8, 16.0, &["q_proj"]) };
    assert!(!upper.same_adapters(&cfg(8, 16.0, &["q_proj"])) && upper.same_adapters(&upper.clone()));
    assert_eq!(upper.to_string(), "rank 8, alpha 16 on q_proj of layers 2..");
}

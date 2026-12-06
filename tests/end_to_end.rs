//! Cross-module scenarios: export/import round trips, HuggingFace import,
//! LoRA on packed weights and corruption detection.

use std::collections::BTreeMap;

use trit::data::{Batch, DataLoader, TokenDataset, Tokens};
use trit::dtype::DType;
use trit::io::safetensors::{self, RawTensor};
use trit::io::{export_trit, load_model, Checkpoint, ExportOptions, HfModel, LoadOptions, ModelFormat, TritFile};
use trit::nn::{LoraConfig, Module};
use trit::optim::{AdamW, AdamWConfig, ConstantLr, Optimizer};
use trit::prelude::*;
use trit::quant::TernaryLayout;
use trit::testing::TempDir;
use trit::train::{evaluate, TrainerConfig};

fn tiny_config(vocab: usize) -> TransformerConfig {
    let mut c = TransformerConfig::new(vocab, 32, 2, 4, 2, 64);
    c.intermediate_size = 48;
    c
}

fn logits(model: &Transformer, ids: &[u32]) -> Tensor {
    no_grad(|| model.forward(&Tokens::single(ids), None))
}

const PROBE: [u32; 7] = [3, 1, 4, 1, 5, 9, 2];

/// Both models produce the same logits on [`PROBE`] within `tol`.
#[track_caller]
fn assert_same_logits(a: &Transformer, b: &Transformer, tol: f32) {
    assert!(logits(a, &PROBE).allclose(&logits(b, &PROBE), tol, tol), "logits differ beyond {tol}");
}

/// Export settings that keep dense tensors bit-exact.
fn lossless() -> ExportOptions {
    ExportOptions { dense_dtype: DType::F32, ..Default::default() }
}

/// One optimiser step on `batch`.
fn sgd_step(model: &Transformer, opt: &mut dyn Optimizer, batch: &Batch) {
    opt.zero_grad();
    model.loss(batch).backward();
    opt.step();
}

#[test]
fn trit_export_reproduces_latent_model() {
    let dir = TempDir::new("export");
    manual_seed(1);
    let mut cfg = tiny_config(40);
    cfg.tie_embeddings = false;
    let model = Transformer::new(cfg).unwrap();
    let tok: AnyTokenizer = CharTokenizer::from_text("abcdefghijklmnopqrstuvwxyz .,").into();
    let path = dir.file("m.trit");
    let opts = lossless();
    let summary = export_trit(&path, &model, Some(&tok), &opts).unwrap();
    assert_eq!(summary.ternary_tensors, 14);

    let loaded = load_model(&path, &LoadOptions::default()).unwrap();
    assert_eq!(loaded.format, ModelFormat::Trit);
    assert_eq!(loaded.model.named_buffers().len(), 14);
    assert_eq!(loaded.tokenizer.unwrap().encode("abc"), tok.encode("abc"));
    assert_same_logits(&loaded.model, &model, 1e-3);

    // Packed models re-export losslessly.
    let again = dir.file("again.trit");
    export_trit(&again, &loaded.model, None, &opts).unwrap();
    let reloaded = TritFile::open(&again).unwrap().to_model().unwrap();
    assert_same_logits(&reloaded, &loaded.model, 1e-6);
}

#[test]
fn corrupted_trit_file_is_rejected() {
    let dir = TempDir::new("corrupt");
    manual_seed(2);
    let model = Transformer::new(tiny_config(20)).unwrap();
    for layout in [TernaryLayout::Planar2, TernaryLayout::OneHot3] {
        let path = dir.file("m.trit");
        export_trit(&path, &model, None, &ExportOptions { ternary_layout: layout, ..Default::default() }).unwrap();
        let file = TritFile::open(&path).unwrap();
        let name = file.tensors().iter().find(|(_, r)| r.dtype == layout.dtype()).map(|(n, _)| n.clone()).unwrap();
        let range = file.data_range(&name).unwrap();
        drop(file);

        let mut bytes = std::fs::read(&path).unwrap();
        bytes[range.start + 3] ^= 0b0000_0100;
        std::fs::write(&path, &bytes).unwrap();
        let err = TritFile::open(&path).err().expect("corruption must be detected").to_string();
        assert!(err.contains(&name) && err.contains("checksum mismatch"), "{layout:?}: {err}");
    }
}

#[test]
fn trit_versions_are_checked() {
    let dir = TempDir::new("versions");
    manual_seed(3);
    let path = dir.file("m.trit");
    let opts = ExportOptions { ternary_layout: TernaryLayout::OneHot3, ..Default::default() };
    export_trit(&path, &Transformer::new(tiny_config(20)).unwrap(), None, &opts).unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    for (version, ok) in [(trit::io::MIN_VERSION, true), (trit::io::VERSION + 1, false)] {
        bytes[4..8].copy_from_slice(&version.to_le_bytes());
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(TritFile::open(&path).is_ok(), ok, "version {version}");
    }
}

#[test]
fn archival_and_compute_layouts_load_identically() {
    let dir = TempDir::new("layouts");
    manual_seed(7);
    let model = Transformer::new(tiny_config(30)).unwrap();
    let load = |layout: TernaryLayout| {
        let path = dir.file(&format!("{layout:?}.trit"));
        export_trit(&path, &model, None, &ExportOptions { ternary_layout: layout, ..lossless() }).unwrap();
        load_model(&path, &LoadOptions::default()).unwrap().model
    };
    let archival = load(TernaryLayout::OneHot3);
    let compute = load(TernaryLayout::Planar2);
    assert_same_logits(&archival, &compute, 1e-6);
    assert_same_logits(&compute, &model, 1e-3);
    // Loaded weights always use the compute layout.
    assert!(archival.named_buffers().iter().all(|(_, b)| match b {
        trit::nn::Buffer::Packed(p) => p.layout() == TernaryLayout::COMPUTE,
        _ => true,
    }));
}

#[test]
fn checkpoint_roundtrip_and_resume() {
    let dir = TempDir::new("ckpt");
    manual_seed(3);
    let model = Transformer::new(tiny_config(16)).unwrap();
    let data: Vec<u32> = (0..600).map(|i| (i * 7 % 13) as u32).collect();
    let mut loader = DataLoader::new(TokenDataset::from_tokens(data, 16), 4);
    let mut opt = AdamW::from_params(model.named_parameters(), AdamWConfig::default());
    for _ in 0..3 {
        sgd_step(&model, &mut opt, &loader.next_batch::<Batch>().unwrap());
    }
    let path = dir.file("c.safetensors");
    Checkpoint::save(&path, &model, Some(&opt), opt.steps(), None).unwrap();

    let ckpt = Checkpoint::open(&path).unwrap();
    assert_eq!(ckpt.step(), 3);
    let loaded = load_model(&path, &LoadOptions { trainable: true, ..Default::default() }).unwrap();
    assert_same_logits(&loaded.model, &model, 0.0);
    let mut resumed = AdamW::from_params(loaded.model.named_parameters(), AdamWConfig::default());
    resumed.load_state_dict(&ckpt.optimizer_state().unwrap().unwrap()).unwrap();
    assert_eq!(resumed.steps(), 3);

    // One more identical step on both copies keeps them identical.
    let b = loader.next_batch::<Batch>().unwrap();
    sgd_step(&model, &mut opt, &b);
    sgd_step(&loaded.model, &mut resumed, &b);
    assert_same_logits(&loaded.model, &model, 1e-6);
}

#[test]
fn huggingface_directory_import() {
    let dir = TempDir::new("hf");
    manual_seed(4);
    let mut cfg = tiny_config(24);
    cfg.tie_embeddings = false;
    let source = Transformer::new(cfg.clone()).unwrap();

    let config = serde_json::json!({
        "architectures": ["LlamaForCausalLM"], "hidden_size": cfg.hidden_size, "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": cfg.num_layers, "num_attention_heads": cfg.num_heads, "num_key_value_heads": cfg.num_kv_heads,
        "vocab_size": cfg.vocab_size, "max_position_embeddings": cfg.max_seq_len, "rms_norm_eps": cfg.norm_eps,
        "rope_theta": cfg.rope_theta, "tie_word_embeddings": false
    });
    std::fs::write(dir.file(trit::io::hf::CONFIG_FILE), config.to_string()).unwrap();
    let mut tensors: Vec<RawTensor> = source
        .named_parameters()
        .into_iter()
        .map(|(n, t)| RawTensor::from_tensor(HfModel::hf_name(&n), &t, DType::BF16).unwrap())
        .collect();
    let second = tensors.split_off(tensors.len() / 2);
    safetensors::save(dir.file("model-00001-of-00002.safetensors"), &tensors, &BTreeMap::new()).unwrap();
    safetensors::save(dir.file("model-00002-of-00002.safetensors"), &second, &BTreeMap::new()).unwrap();

    let latent = load_model(dir.path(), &LoadOptions { latent: true, trainable: true, ..Default::default() }).unwrap();
    assert_eq!(latent.format, ModelFormat::HuggingFace);
    assert!(latent.model.named_buffers().is_empty());
    // A tokenizer.json of an unsupported kind (SentencePiece-style byte fallback)
    // is skipped instead of failing the model load.
    let unsupported = serde_json::json!({"model": {"type": "BPE", "byte_fallback": true, "vocab": {}, "merges": []}});
    std::fs::write(dir.file(trit::io::hf::TOKENIZER_FILE), unsupported.to_string()).unwrap();
    let packed = load_model(dir.path(), &LoadOptions::default()).unwrap();
    assert!(packed.tokenizer.is_none());
    // 14 packed projections + the frozen bf16 embedding and lm_head used in place.
    assert_eq!(packed.model.named_buffers().len(), 16);
    // bf16 storage perturbs weights slightly; packing must match the latent model exactly.
    assert_same_logits(&packed.model, &latent.model, 1e-3);
    assert_same_logits(&latent.model, &source, 0.1);
}

/// A Qwen3-style HuggingFace checkpoint whose projections, embedding and head
/// are ternary in 128-column groups (as PrismML Bonsai) is packed losslessly
/// and matches the same weights evaluated densely.
#[test]
fn group_ternary_qwen3_import() {
    use trit::io::{HfModel, SourceBuilder};
    use trit::nn::{ProjectionKind, RopeScaling};
    let dir = TempDir::new("qwen3");
    manual_seed(8);
    let mut cfg = TransformerConfig::new(40, 256, 2, 4, 2, 64);
    (cfg.intermediate_size, cfg.head_dim, cfg.tie_embeddings, cfg.qk_norm) = (320, 32, true, true);
    cfg.rope_scaling = Some(RopeScaling::yarn(4.0, 16));
    let source = Transformer::new(cfg.clone()).unwrap();

    let config = serde_json::json!({
        "architectures": ["Qwen3ForCausalLM"], "hidden_size": cfg.hidden_size, "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": cfg.num_layers, "num_attention_heads": cfg.num_heads, "num_key_value_heads": cfg.num_kv_heads,
        "head_dim": cfg.head_dim, "vocab_size": cfg.vocab_size, "max_position_embeddings": cfg.max_seq_len,
        "rms_norm_eps": cfg.norm_eps, "rope_theta": cfg.rope_theta, "tie_word_embeddings": true,
        "rope_scaling": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 16}
    });
    std::fs::write(dir.file(trit::io::hf::CONFIG_FILE), config.to_string()).unwrap();
    // Ternarise every matrix in 128-column groups with its own magnitude.
    let group_ternary = |t: &Tensor| -> Tensor {
        let v: Vec<f32> = t
            .to_vec()
            .chunks(t.size(1))
            .flat_map(|row| row.chunks(128).enumerate().map(|(g, c)| (0.01 * (1 + g % 7) as f32, c.to_vec())).collect::<Vec<_>>())
            .flat_map(|(m, chunk)| chunk.into_iter().map(move |x| if x.abs() < 0.01 { 0.0 } else { m * x.signum() }))
            .collect();
        Tensor::from_vec(v, t.shape().clone())
    };
    let tensors: Vec<RawTensor> = source
        .named_parameters()
        .into_iter()
        .map(|(n, t)| {
            let t = if t.ndim() == 2 { group_ternary(&t) } else { t };
            RawTensor::from_tensor(HfModel::hf_name(&n), &t, DType::F16).unwrap()
        })
        .collect();
    safetensors::save(dir.file("model.safetensors"), &tensors, &BTreeMap::new()).unwrap();

    let packed = load_model(dir.path(), &LoadOptions::default()).unwrap().model;
    let c = packed.config();
    assert!(c.qk_norm && c.activation_blocks && c.rope_scaling.is_some());
    // 14 projections and the tied embedding, all packed with block scales.
    assert_eq!(packed.named_buffers().len(), 15);
    let hf = HfModel::open(dir.path()).unwrap();
    let mut dense_cfg = c.clone();
    (dense_cfg.projection, dense_cfg.lm_head) = (ProjectionKind::Dense, ProjectionKind::Dense);
    let dense = Transformer::build(dense_cfg.clone(), &mut SourceBuilder::new(&hf).trainable(true)).unwrap();
    dense_cfg.quantize_activations = false;
    let exact = Transformer::build(dense_cfg, &mut SourceBuilder::new(&hf).trainable(true)).unwrap();
    let mut f32_cfg = c.clone();
    f32_cfg.quantize_activations = false;
    let packed_f32 = Transformer::build(f32_cfg, &mut SourceBuilder::new(&hf).ternary_mode(trit::io::TernaryMode::Pack)).unwrap();
    // f32 activations: packing is lossless.
    assert_same_logits(&packed_f32, &exact, 1e-3);
    // int8 activations with per-block scales stay close to full precision.
    assert_same_logits(&packed, &dense, 0.1);

    let path = dir.file("q.trit");
    export_trit(&path, &packed, None, &ExportOptions::default()).unwrap();
    let file = TritFile::open(&path).unwrap();
    assert!(file.tensors().keys().any(|k| k.ends_with(trit::io::BLOCK_SCALES_SUFFIX)));
    assert_same_logits(&file.to_model().unwrap(), &packed, 0.0);
}

/// Packed mixture-of-experts models (grouped expert kernels) reproduce the
/// latent model they were exported from.
#[test]
fn moe_export_matches_latent_model() {
    let dir = TempDir::new("moe");
    manual_seed(21);
    let mut cfg = tiny_config(30);
    cfg.moe = Some(trit::models::MoeConfig {
        num_experts: 8,
        experts_per_token: 3,
        expert_intermediate_size: 24,
        normalize_weights: true,
        ..trit::models::MoeConfig::DEFAULTS
    });
    cfg.mlp_clamp = Some(0.1);
    let latent = Transformer::new(cfg).unwrap();
    let path = dir.file("moe.trit");
    export_trit(&path, &latent, None, &lossless()).unwrap();
    let packed = load_model(&path, &LoadOptions::default()).unwrap().model;
    assert_eq!(packed.named_buffers().len(), 2 * (4 + 8 * 3));
    assert_same_logits(&packed, &latent, 1e-3);
}

/// An 8-bit embedding table and output head stay close to the 16-bit ones and
/// survive a round trip through `.trit`.
#[test]
fn q8_head_export() {
    let dir = TempDir::new("q8");
    manual_seed(31);
    let mut cfg = tiny_config(40);
    cfg.tie_embeddings = false;
    let model = Transformer::new(cfg).unwrap();
    let f16 = dir.file("f16.trit");
    export_trit(&f16, &model, None, &ExportOptions::default()).unwrap();
    let q8 = dir.file("q8.trit");
    export_trit(&q8, &model, None, &ExportOptions { head_dtype: Some(DType::Q8), ..Default::default() }).unwrap();
    let (a, b) = (load_model(&f16, &LoadOptions::default()).unwrap().model, load_model(&q8, &LoadOptions::default()).unwrap().model);
    let kinds: Vec<&str> = b
        .named_buffers()
        .iter()
        .filter_map(|(n, b)| matches!(b, trit::nn::Buffer::Q8(_)).then_some(n.as_str()))
        .collect::<Vec<_>>()
        .into_iter()
        .map(|_| "q8")
        .collect();
    assert_eq!(kinds.len(), 2, "embedding and lm_head are 8-bit");
    assert_same_logits(&a, &b, 0.05);
    // Re-exporting keeps the 8-bit tensors as they are.
    let again = dir.file("again.trit");
    export_trit(&again, &b, None, &ExportOptions::default()).unwrap();
    assert_same_logits(&load_model(&again, &LoadOptions::default()).unwrap().model, &b, 0.0);
}

/// Weights folded with signed Hadamard rotations (`W' = W S H`, rows of the
/// embedding table `e' = H (s ⊙ e)`) reproduce the original model once the
/// signs are loaded with them.
#[test]
fn hadamard_folded_checkpoint_matches_original() {
    use trit::nn::{ProjectionKind, Rotation};
    let dir = TempDir::new("hadamard");
    manual_seed(41);
    let mut cfg = tiny_config(24);
    (cfg.tie_embeddings, cfg.projection, cfg.lm_head, cfg.quantize_activations) =
        (false, ProjectionKind::Dense, ProjectionKind::Dense, false);
    let source = Transformer::new(cfg.clone()).unwrap();
    let config = serde_json::json!({
        "architectures": ["LlamaForCausalLM"], "hidden_size": cfg.hidden_size, "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": cfg.num_layers, "num_attention_heads": cfg.num_heads, "num_key_value_heads": cfg.num_kv_heads,
        "vocab_size": cfg.vocab_size, "max_position_embeddings": cfg.max_seq_len, "rms_norm_eps": cfg.norm_eps,
        "rope_theta": cfg.rope_theta, "tie_word_embeddings": false, "hadamard_config": "hadamard.json"
    });
    std::fs::write(dir.file(trit::io::hf::CONFIG_FILE), config.to_string()).unwrap();
    let manifest = serde_json::json!({"prism.hadamard.block_size": 16, "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard", "prism.hadamard.axis": "input-last-dimension"});
    std::fs::write(dir.file("hadamard.json"), manifest.to_string()).unwrap();
    let signs = |width: usize| Tensor::from_vec((0..width).map(|i| if (i * 7 + width) % 5 < 2 { -1.0 } else { 1.0 }).collect(), [width]);
    let mut tensors = Vec::new();
    for (name, t) in source.named_parameters() {
        let rotate = t.ndim() == 2;
        let mut data = t.to_vec();
        if rotate {
            let s = signs(t.size(1));
            Rotation::new(16, s.clone()).unwrap().apply(&mut data, false);
            let base = name.trim_end_matches(".weight");
            tensors.push(RawTensor::from_tensor(HfModel::hf_name(&format!("{base}.signs")), &s, DType::F32).unwrap());
        }
        tensors.push(RawTensor::from_tensor(HfModel::hf_name(&name), &Tensor::from_vec(data, t.shape().clone()), DType::F32).unwrap());
    }
    safetensors::save(dir.file("model.safetensors"), &tensors, &BTreeMap::new()).unwrap();
    let mut loaded_cfg = HfModel::open(dir.path()).unwrap().config().clone();
    assert_eq!(loaded_cfg.hadamard_block, Some(16));
    (loaded_cfg.projection, loaded_cfg.lm_head, loaded_cfg.quantize_activations) = (ProjectionKind::Dense, ProjectionKind::Dense, false);
    let hf = HfModel::open(dir.path()).unwrap();
    let folded = Transformer::build(loaded_cfg, &mut trit::io::SourceBuilder::new(&hf).trainable(true)).unwrap();
    assert_same_logits(&folded, &source, 1e-4);
}

#[test]
fn lora_finetuning_on_packed_base() {
    let dir = TempDir::new("lora");
    manual_seed(5);
    let base = Transformer::new(tiny_config(12)).unwrap();
    // A random frozen embedding of std 0.02 bounds tied logits to ±0.6; give the
    // base the scale a pretrained model would have.
    let emb = base.state_dict()["embed_tokens.weight"].clone();
    emb.data_mut().iter_mut().for_each(|v| *v *= 25.0);
    let base_path = dir.file("base.trit");
    export_trit(&base_path, &base, None, &lossless()).unwrap();

    let lora = LoraConfig { rank: 4, alpha: 8.0, targets: vec![] };
    let model = load_model(&base_path, &LoadOptions { lora: Some(lora), ..Default::default() }).unwrap().model;
    model.freeze_except(&LoraConfig::is_adapter_param);
    let trainable: Vec<String> = model.trainable_parameters().into_iter().map(|(n, _)| n).collect();
    assert_eq!(trainable.len(), 2 * 7 * 2);
    assert!(trainable.iter().all(|n| LoraConfig::is_adapter_param(n)));
    // Zero-initialised B: the adapted model starts exactly at the base.
    let packed_base = load_model(&base_path, &LoadOptions::default()).unwrap().model;
    assert_same_logits(&model, &packed_base, 1e-6);

    let data: Vec<u32> = (0..800).map(|i| [2, 7, 7, 3][i % 4]).collect();
    let mut train = DataLoader::new(TokenDataset::from_tokens(data, 16).with_stride(3), 8).shuffle(1);
    let before = evaluate(&model, &mut train, 4, 0).loss;
    let opt = AdamW::from_params(model.trainable_parameters(), AdamWConfig { lr: 1e-2, weight_decay: 0.0, ..Default::default() });
    let mut trainer = Trainer::new(
        &model,
        Box::new(opt),
        Box::new(ConstantLr(2e-2)),
        TrainerConfig { max_steps: 150, log_every: 0, ..Default::default() },
    );
    trainer.fit(&mut train, None, |_| {});
    let after = evaluate(&model, &mut train, 4, 0).loss;
    assert!(after < 0.6 * before, "LoRA did not learn: {before} -> {after}");

    let tuned_path = dir.file("tuned.trit");
    export_trit(&tuned_path, &model, None, &lossless()).unwrap();
    let tuned = load_model(&tuned_path, &LoadOptions::default()).unwrap().model;
    assert!(tuned.config().lora.is_some());
    assert_same_logits(&tuned, &model, 1e-5);
}

#[test]
fn generator_streams_from_exported_model() {
    let dir = TempDir::new("gen");
    manual_seed(6);
    let tok = BpeTokenizer::train(["hello world hello trit world"], 270, 1);
    let model = Transformer::new(tiny_config(tok.vocab_size())).unwrap();
    let path = dir.file("g.trit");
    export_trit(&path, &model, Some(&tok.clone().into()), &ExportOptions::default()).unwrap();
    let loaded = load_model(&path, &LoadOptions::default()).unwrap();
    let tok = loaded.tokenizer.unwrap();
    let mut gen = Generator::new(&loaded.model, 64).unwrap();
    let cfg = GenerationConfig {
        max_new_tokens: 10,
        sampling: SamplingConfig { seed: Some(1), ..Default::default() },
        eos_id: None,
        stop_tokens: vec![],
        checkpoint_before: None,
    };
    let mut seen = 0;
    let out = gen
        .generate(&tok.encode("hello"), &cfg, |_| {
            seen += 1;
            true
        })
        .unwrap();
    assert_eq!(out.tokens.len(), 10);
    assert_eq!(seen, 10);
    assert!(out.stats.decode_tokens_per_sec() > 0.0);
}

/// Write a safetensors file of `(name, dtype, shape, bytes)` entries (any dtype, e.g. MLX's `U32` codes).
fn write_safetensors(path: &std::path::Path, entries: &[(String, &str, Vec<usize>, Vec<u8>)], metadata: serde_json::Value) {
    let mut header = serde_json::Map::from_iter([("__metadata__".to_string(), metadata)]);
    let mut offset = 0;
    for (name, dtype, shape, bytes) in entries {
        header.insert(name.clone(), serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes.len()] }));
        offset += bytes.len();
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header);
    entries.iter().for_each(|e| out.extend(&e.3));
    std::fs::write(path, out).unwrap();
}

/// The matrix `w` (`[rows, cols]`) snapped to MLX's affine 4-bit grid of
/// 32-column groups, as `(u32 codes, f16 scales, f16 biases)` safetensors bytes.
fn mlx_4bit(w: &Tensor) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    use trit::dtype::Half;
    let f16 = |x: f32| Half::F16.decode(Half::F16.encode(x));
    let (mut codes, mut scales, mut biases) = (vec![0u32; w.numel() / 8], Vec::new(), Vec::new());
    for (g, group) in w.data_mut().chunks_mut(32).enumerate() {
        let (lo, hi) = group.iter().fold((f32::MAX, f32::MIN), |(lo, hi), &x| (lo.min(x), hi.max(x)));
        let (scale, bias) = (f16((hi - lo) / 15.0), f16(lo));
        for (j, x) in group.iter_mut().enumerate() {
            let q = ((*x - bias) / scale).round().clamp(0.0, 15.0);
            *x = q * scale + bias;
            codes[(32 * g + j) / 8] |= (q as u32) << (4 * (j % 8));
        }
        scales.extend(Half::F16.encode(scale).to_le_bytes());
        biases.extend(Half::F16.encode(bias).to_le_bytes());
    }
    (codes.iter().flat_map(|c| c.to_le_bytes()).collect(), scales, biases)
}

/// A multi-token prediction head distributed as an MLX sidecar (llama.cpp
/// names, affine 4-bit matrices, as Ternary-Bonsai-2.5-27B's) is attached
/// to a model, stored as q8 in `.trit` files and read back unchanged.
#[test]
fn mtp_sidecar_import_and_export() {
    use trit::io::{MtpSidecar, SourceBuilder};
    let dir = TempDir::new("mtp");
    // MLX groups of 32 columns.
    let cfg = TransformerConfig { intermediate_size: 64, ..tiny_config(40) };
    manual_seed(51);
    let source = Transformer::new(TransformerConfig { mtp_layers: 1, ..cfg.clone() }).unwrap();
    // The same weights without the head (built last).
    manual_seed(51);
    let base = Transformer::new(cfg).unwrap();
    let stems = [
        ("fc", "nextn.eh_proj"),
        ("pre_fc_norm_embedding", "nextn.enorm"),
        ("pre_fc_norm_hidden", "nextn.hnorm"),
        ("norm", "nextn.shared_head_norm"),
        ("layers.0.input_layernorm", "attn_norm"),
        ("layers.0.post_attention_layernorm", "post_attention_norm"),
        ("layers.0.self_attn.q_proj", "attn_q"),
        ("layers.0.self_attn.k_proj", "attn_k"),
        ("layers.0.self_attn.v_proj", "attn_v"),
        ("layers.0.self_attn.o_proj", "attn_output"),
        ("layers.0.mlp.gate_proj", "ffn_gate"),
        ("layers.0.mlp.up_proj", "ffn_up"),
        ("layers.0.mlp.down_proj", "ffn_down"),
    ];
    let weights = source.state_dict();
    let mut entries = Vec::new();
    for (name, stem) in stems {
        let w = &weights[&format!("mtp.{name}.weight")];
        let shape = w.dims().to_vec();
        if shape.len() == 2 {
            let (codes, scales, biases) = mlx_4bit(w);
            let groups = vec![shape[0], shape[1] / 32];
            entries.push((format!("{stem}.weight"), "U32", vec![shape[0], shape[1] / 8], codes));
            entries.push((format!("{stem}.scales"), "F16", groups.clone(), scales));
            entries.push((format!("{stem}.biases"), "F16", groups, biases));
        } else {
            entries.push((format!("{stem}.weight"), "F32", shape, DType::F32.encode_f32(&w.data()).unwrap()));
        }
    }
    let sidecar = dir.file("head.safetensors");
    write_safetensors(&sidecar, &entries, serde_json::json!({ "format": "mlx", "bits": "4", "group_size": "32" }));

    let head = MtpSidecar::open(&sidecar).unwrap();
    let attached = base.with_mtp(MtpSidecar::LAYERS, &mut SourceBuilder::new(&head)).unwrap();
    let probe = |m: &Transformer| {
        no_grad(|| {
            let hidden = m.forward_hidden(&Tokens::single(&PROBE), None);
            m.forward_mtp(&PROBE[1..], &hidden.narrow(1, 0, PROBE.len() - 1), 0, &mut m.new_mtp_cache(16, DType::F32).unwrap())
        })
    };
    // 4-bit weights are exact; their 8-bit copies nearly so.
    assert!(probe(&attached).allclose(&probe(&source), 2e-2, 2e-2));

    let path = dir.file("mtp.trit");
    export_trit(&path, &attached, None, &lossless()).unwrap();
    let file = TritFile::open(&path).unwrap();
    assert_eq!(file.config().mtp_layers, 1);
    assert_eq!(file.tensors()["mtp.fc.weight"].dtype, DType::Q8);
    // (The latent ternary layers of the model itself are packed now.)
    assert!(probe(&file.to_model().unwrap()).allclose(&probe(&attached), 1e-3, 1e-3));

    assert!(MtpSidecar::open(&path).is_err(), "a .trit file is no sidecar");
}

/// Tiny Gemma-4-shaped model: hybrid sliding/full attention with K=V global
/// layers, v-norm, sandwich norms, gelu, softcap — exercises every new seam.
#[test]
fn gemma4_shaped_tiny_forward() {
    manual_seed(7);
    let mut cfg = tiny_config(50);
    cfg.activation = trit::models::ActivationKind::Gelu;
    cfg.final_logit_softcap = Some(30.0);
    cfg.attention_scale = Some(1.0);
    cfg.embedding_scale = Some((cfg.hidden_size as f32).sqrt());
    cfg.sandwich_norms = true;
    cfg.v_norm = true;
    cfg.sliding_window = Some(7);
    cfg.num_layers = 2;
    cfg.layer_types = (0..cfg.num_layers)
        .map(|i| if i % 2 == 1 { trit::models::LayerAttention::Full } else { trit::models::LayerAttention::Sliding })
        .collect();
    cfg.layer_scalar = true;
    cfg.full_attention = Some(trit::models::AttentionOverride {
        num_kv_heads: 1,
        head_dim: cfg.head_dim,
        k_eq_v: true,
        rope_theta: Some(1e6),
        rotary_fraction: Some(0.5),
        rope_proportional: true,
    });
    cfg.validate().expect("valid");
    let model = Transformer::new(cfg).expect("build");
    let out = logits(&model, &PROBE).to_vec();
    assert!(out.iter().all(|x| x.is_finite()));
    let names: Vec<String> = model.named_parameters().iter().map(|(n, _)| n.clone()).collect();
    assert!(names.iter().any(|n| n == "layers.0.self_attn.v_proj.weight"), "{names:?}");
    assert!(!names.iter().any(|n| n == "layers.1.self_attn.v_proj.weight"), "{names:?}");
    assert!(names.iter().any(|n| n.contains("post_attention_layernorm")));
    assert!(names.iter().any(|n| n.contains("pre_feedforward_layernorm")));
    assert!(names.iter().any(|n| n.contains("post_feedforward_layernorm")));
    // v_norm is weight-less: no parameters for it.
    assert!(!names.iter().any(|n| n.contains("v_norm")));
    // Every layer carries its trained residual scalar.
    assert!(names.iter().any(|n| n == "layers.0.layer_scalar"), "{names:?}");
    assert!(names.iter().any(|n| n == "layers.1.layer_scalar"), "{names:?}");
}

/// DeepSeek/GLM-shaped MoE: sigmoid routing with correction bias, shared
/// expert, dense first layer.
#[test]
fn glm_shaped_moe_tiny_forward() {
    manual_seed(8);
    let mut cfg = tiny_config(50);
    cfg.num_layers = 2;
    cfg.moe = Some(trit::models::MoeConfig {
        num_experts: 4,
        experts_per_token: 2,
        expert_intermediate_size: 16,
        normalize_weights: true,
        routing: trit::models::Routing::Sigmoid,
        dense_layers: 1,
        shared_intermediate_size: 16,
        routed_scaling_factor: 2.5,
        n_group: 0,
        topk_group: 0,
    });
    cfg.validate().expect("valid");
    let model = Transformer::new(cfg).expect("build");
    let out = logits(&model, &PROBE).to_vec();
    assert!(out.iter().all(|x| x.is_finite()));
    let names: Vec<String> = model.named_parameters().iter().map(|(n, _)| n.clone()).collect();
    assert!(names.iter().any(|n| n == "layers.0.mlp.gate_proj.weight"), "dense first layer: {names:?}");
    assert!(names.iter().any(|n| n == "layers.1.mlp.gate.e_score_correction_bias"), "{names:?}");
    assert!(names.iter().any(|n| n == "layers.1.mlp.shared_experts.gate_proj.weight"), "{names:?}");
}

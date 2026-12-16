//! Cross-module scenarios: HuggingFace directory imports (dense, group-
//! ternary, Hadamard-folded) and multi-token prediction sidecars.

mod common;

use std::collections::BTreeMap;

use common::models::{assert_same_logits, lossless, tiny_config, PROBE};
use trit::data::Tokens;
use trit::dtype::DType;
use trit::io::safetensors::{self, RawTensor};
use trit::io::{export_trit, load_model, ExportOptions, HfModel, LoadOptions, ModelFormat, TritFile};
use trit::nn::Module;
use trit::prelude::*;
use trit::testing::TempDir;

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

    let listed = HfModel::open(dir.path()).unwrap().tensor_entries();
    assert_eq!(listed.len(), source.named_parameters().len());
    assert!(listed.iter().all(|e| e.dtype == "BF16" && e.nbytes == Some(2 * e.shape.iter().product::<usize>() as u64)), "{listed:?}");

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
    // 4-bit weights are exact; their 8-bit copies nearly so, as are the
    // 8-bit activations the integer q8 kernels use (about 1% here).
    assert!(probe(&attached).allclose(&probe(&source), 4e-2, 4e-2));

    let path = dir.file("mtp.trit");
    export_trit(&path, &attached, None, &lossless()).unwrap();
    let file = TritFile::open(&path).unwrap();
    assert_eq!(file.config().mtp_layers, 1);
    assert_eq!(file.tensors()["mtp.fc.weight"].dtype, DType::Q8);
    // (The latent ternary layers of the model itself are packed now.)
    assert!(probe(&file.to_model().unwrap()).allclose(&probe(&attached), 1e-3, 1e-3));

    assert!(MtpSidecar::open(&path).is_err(), "a .trit file is no sidecar");
}

//! Vision-language models through the file formats: `.trit` round trips
//! of the vision tower (16-bit and 8-bit), and HuggingFace / mlx-vlm imports.

use std::collections::BTreeMap;
use std::sync::Arc;

use trit::dtype::DType;
use trit::image::ImagePatches;
use trit::io::safetensors::{self, RawTensor};
use trit::io::{export_trit, load_model, ExportOptions, LoadOptions, TritFile};
use trit::nn::Module;
use trit::prelude::*;
use trit::stats::all_close;
use trit::testing::{png, tiny_vision_config, TempDir};

fn model() -> Transformer {
    manual_seed(41);
    Transformer::new(tiny_vision_config(false)).unwrap()
}

fn image(model: &Transformer) -> Arc<ImagePatches> {
    let file = png(24, 16, |x, y| [(x * 10) as u8, (y * 15) as u8, ((x + y) * 5) as u8]);
    Arc::new(model.vision().unwrap().config().processor(None).load(&file).unwrap())
}

fn encode(model: &Transformer, img: &ImagePatches) -> Vec<f32> {
    model.vision().expect("a vision tower").encode(img).unwrap()
}

#[test]
fn vision_tower_round_trips_through_trit_files() {
    let dir = TempDir::new("vision-trit");
    let source = model();
    let img = image(&source);
    let want = encode(&source, &img);
    for (name, vision_dtype, stored, tol) in [("f16", None, DType::F16, 2e-2), ("q8", Some(DType::Q8), DType::Q8, 5e-2)] {
        let path = dir.file(&format!("{name}.trit"));
        export_trit(&path, &source, None, &ExportOptions { vision_dtype, ..Default::default() }).unwrap();
        let file = TritFile::open(&path).unwrap();
        assert_eq!(file.tensors()["visual.blocks.0.attn.qkv.weight"].dtype, stored, "{name}");
        // Biases, norms and the position table stay in the dense type.
        assert_eq!(file.tensors()["visual.pos_embed.weight"].dtype, DType::F16);
        assert_eq!(file.tensors()["visual.merger.norm.bias"].dtype, DType::F16);
        assert!(file.config().vision.is_some() && file.config().mrope.is_some());
        let loaded = load_model(&path, &LoadOptions::default()).unwrap().model;
        assert!(all_close(&encode(&loaded, &img), &want, tol, tol), "{name}");
        // Without the tower the language model is unchanged.
        let text = load_model(&path, &LoadOptions { no_vision: true, ..Default::default() }).unwrap().model;
        assert!(text.vision().is_none());
        assert!(text.named_buffers().iter().all(|(n, _)| !n.starts_with("visual.")));
        let ids = [10u32, 20, 30];
        let logits = |m: &Transformer| no_grad(|| m.forward(&trit::data::Tokens::single(&ids), None).to_vec());
        assert_eq!(logits(&text), logits(&loaded));
    }
    // A text-only model's file has no vision section at all.
    let mut cfg = tiny_vision_config(false);
    (cfg.vision, cfg.mrope) = (None, None);
    let text = dir.file("text.trit");
    export_trit(&text, &Transformer::new(cfg).unwrap(), None, &ExportOptions::default()).unwrap();
    let header = String::from_utf8_lossy(&std::fs::read(&text).unwrap()[..4096]).into_owned();
    assert!(!header.contains("\"vision\"") && !header.contains("visual."));
}

/// The same tower written as a `transformers` checkpoint (`model.visual.*`,
/// `Conv3d` kernel `[out, c, t, h, w]`) and as an mlx-vlm pack
/// (`vision_tower.*`, kernel `[out, t, h, w, c]`) imports identically.
#[test]
fn huggingface_and_mlx_vision_layouts_import_alike() {
    let source = model();
    let cfg = source.config().clone();
    let v = cfg.vision.clone().unwrap();
    let img = image(&source);
    let want = encode(&source, &img);
    let config = serde_json::json!({
        "architectures": ["Qwen3VLForConditionalGeneration"],
        "image_token_id": v.image_token_id, "vision_start_token_id": v.vision_start_token_id, "vision_end_token_id": v.vision_end_token_id,
        "text_config": {
            "model_type": "qwen3_vl_text", "hidden_size": cfg.hidden_size, "intermediate_size": cfg.intermediate_size,
            "num_hidden_layers": cfg.num_layers, "num_attention_heads": cfg.num_heads, "num_key_value_heads": cfg.num_kv_heads,
            "head_dim": cfg.head_dim, "vocab_size": cfg.vocab_size, "max_position_embeddings": cfg.max_seq_len,
            "rms_norm_eps": cfg.norm_eps, "tie_word_embeddings": true, "attn_output_gate": true,
            "rope_parameters": { "rope_type": "default", "rope_theta": cfg.rope_theta, "partial_rotary_factor": 0.5,
                                  "mrope_section": [2, 1, 1], "mrope_interleaved": true }
        },
        "vision_config": {
            "depth": v.depth, "hidden_size": v.hidden_size, "intermediate_size": v.intermediate_size, "num_heads": v.num_heads,
            "patch_size": v.patch_size, "temporal_patch_size": v.temporal_patch_size, "spatial_merge_size": v.spatial_merge_size,
            "out_hidden_size": v.out_hidden_size, "num_position_embeddings": v.num_position_embeddings,
            "hidden_act": "gelu_pytorch_tanh", "deepstack_visual_indexes": []
        }
    });
    let preprocessor = serde_json::json!({ "size": { "shortest_edge": 64, "longest_edge": 1024 }, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5] });
    let (p, t) = (v.patch_size, v.temporal_patch_size);
    for (lm_prefix, vision_prefix, mlx) in
        [("model.language_model.", "model.visual.", false), ("language_model.model.", "vision_tower.", true)]
    {
        let dir = TempDir::new(if mlx { "vision-mlx" } else { "vision-hf" });
        std::fs::write(dir.file("config.json"), config.to_string()).unwrap();
        std::fs::write(dir.file("preprocessor_config.json"), preprocessor.to_string()).unwrap();
        let tensors: Vec<RawTensor> = source
            .named_parameters()
            .into_iter()
            .map(|(n, w)| {
                let Some(rest) = n.strip_prefix("visual.") else {
                    return RawTensor::from_tensor(format!("{lm_prefix}{n}"), &w, DType::F32).unwrap();
                };
                let w = match rest {
                    "patch_embed.proj.weight" if mlx => w.reshape([v.hidden_size, 3, t, p, p]).permute(&[0, 2, 3, 4, 1]),
                    "patch_embed.proj.weight" => w.reshape([v.hidden_size, 3, t, p, p]),
                    _ => w,
                };
                RawTensor::from_tensor(format!("{vision_prefix}{rest}"), &w, DType::F32).unwrap()
            })
            .collect();
        safetensors::save(dir.file("model.safetensors"), &tensors, &BTreeMap::new()).unwrap();
        let imported = load_model(dir.path(), &LoadOptions::default()).unwrap().model;
        let iv = imported.config().vision.as_ref().unwrap();
        assert_eq!((iv.preprocessing.min_pixels, iv.preprocessing.max_pixels, iv.image_token_id), (64, 1024, v.image_token_id));
        assert_eq!(imported.config().mrope, cfg.mrope);
        assert!(all_close(&encode(&imported, &img), &want, 1e-4, 1e-4), "mlx {mlx}");
        assert!(load_model(dir.path(), &LoadOptions { no_vision: true, ..Default::default() }).unwrap().model.vision().is_none());
    }
}

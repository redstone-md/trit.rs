use super::*;
use crate::io::{Checkpoint, LoadOptions, SourceBuilder};
use crate::nn::names::LORA_B;
use crate::testing::TempDir;

/// A random model without adapters, saved as `base.safetensors` in `dir`.
fn base(dir: &TempDir) -> Checkpoint {
    crate::rng::manual_seed(3);
    let path = dir.file("base.safetensors");
    Checkpoint::save(&path, &Transformer::new(TransformerConfig::new(40, 32, 2, 4, 2, 64)).unwrap(), None, 0, None).unwrap();
    Checkpoint::open(&path).unwrap()
}

/// The model of `base` with `lora` adapters whose `B` is random.
fn adapt(base: &Checkpoint, lora: LoraConfig) -> Transformer {
    let cfg = TransformerConfig { lora: Some(lora), ..base.config().clone() };
    let model = Transformer::build(cfg, &mut SourceBuilder::new(base).init_missing_adapters(true)).unwrap();
    for (_, b) in model.named_parameters().into_iter().filter(|(name, _)| name.ends_with(LORA_B)) {
        b.copy_(&Tensor::randn(b.dims().to_vec())).unwrap();
    }
    model
}

fn q_and_down() -> LoraConfig {
    LoraConfig { rank: 2, alpha: 4.0, targets: vec!["q_proj".into(), "down_proj".into()], layers: None }
}

/// Rewrite the adapter file at `path` with its tensors and metadata changed by `edit`.
fn rewrite(path: &Path, edit: impl FnOnce(&mut Vec<RawTensor>, &mut BTreeMap<String, String>)) {
    let st = SafeTensors::open(path).unwrap();
    let mut tensors: Vec<RawTensor> = st.names().map(|n| RawTensor::from_tensor(n, &st.tensor(n).unwrap(), DType::F32).unwrap()).collect();
    let mut metadata = st.metadata().clone();
    drop(st);
    edit(&mut tensors, &mut metadata);
    safetensors::save(path, &tensors, &metadata).unwrap();
}

#[test]
fn adapters_round_trip_with_their_settings() {
    let dir = TempDir::new("adapter-roundtrip");
    let model = adapt(&base(&dir), q_and_down());
    let path = dir.file("a.safetensors");
    let bytes = save_adapter(&path, &model, DType::F32).unwrap();
    assert_eq!(bytes, std::fs::metadata(&path).unwrap().len());

    let adapter = load_adapter(&path).unwrap();
    assert_eq!(adapter.config(), model.config().lora.as_ref().unwrap());
    assert_eq!(adapter.base_fingerprint(), model.base_fingerprint());
    assert_eq!(adapter.tensors.len(), 2 * 2 * 2, "q_proj and down_proj of two layers");
    for (name, t) in model.named_parameters().into_iter().filter(|(n, _)| LoraConfig::is_adapter_param(n)) {
        assert_eq!(adapter.tensors.tensor(&name).unwrap().to_vec(), t.to_vec(), "{name}");
    }
}

#[test]
fn adapters_replace_those_of_the_base() {
    let dir = TempDir::new("adapter-replace");
    let base = base(&dir);
    let model = adapt(&base, q_and_down());
    let path = dir.file("a.safetensors");
    save_adapter(&path, &model, DType::F32).unwrap();
    // The base now stores adapters of another rank on every projection.
    let tuned = dir.file("tuned.safetensors");
    Checkpoint::save(&tuned, &adapt(&base, LoraConfig { rank: 3, targets: Vec::new(), ..q_and_down() }), None, 0, None).unwrap();
    let tuned = Checkpoint::open(&tuned).unwrap();

    let built = load_adapter(&path)
        .unwrap()
        .build(&tuned, tuned.config().clone(), |source, cfg| Transformer::build(cfg, &mut SourceBuilder::new(source)))
        .unwrap();
    assert_eq!(built.config().lora, model.config().lora);
    assert_eq!(built.parameter_names(), model.parameter_names());
    for ((name, a), (_, b)) in built.named_parameters().iter().zip(model.named_parameters()) {
        assert_eq!(a.to_vec(), b.to_vec(), "{name}");
    }
}

#[test]
fn only_adapter_files_open() {
    let dir = TempDir::new("adapter-reject");
    let base = base(&dir);
    let model = adapt(&base, q_and_down());
    let path = dir.file("x.safetensors");
    assert!(save_adapter(&path, &model, DType::Ternary2).is_err());
    let plain = Transformer::build(base.config().clone(), &mut SourceBuilder::new(&base)).unwrap();
    let err = save_adapter(&path, &plain, DType::F16).unwrap_err().to_string();
    assert!(err.contains("no LoRA adapters"), "{err}");

    // A checkpoint is no adapter, nor is an adapter file with other tensors.
    Checkpoint::save(&path, &model, None, 0, None).unwrap();
    let err = Adapter::open(&path).err().unwrap().to_string();
    assert!(err.contains("not a LoRA adapter"), "{err}");
    save_adapter(&path, &model, DType::F16).unwrap();
    rewrite(&path, |tensors, _| tensors.push(RawTensor::from_tensor("norm.weight", &Tensor::ones([32]), DType::F32).unwrap()));
    let err = Adapter::open(&path).err().unwrap().to_string();
    assert!(err.contains("'norm.weight' is not a LoRA adapter tensor"), "{err}");

    // Files of the first, unreleased format recorded a base fingerprint of
    // the stored bytes, which no model computes any more.
    save_adapter(&path, &model, DType::F16).unwrap();
    rewrite(&path, |_, metadata| drop(metadata.remove(VERSION_KEY)));
    let err = Adapter::open(&path).err().unwrap().to_string();
    assert!(err.contains("development version of trit") && err.contains("train it again"), "{err}");
    rewrite(&path, |_, metadata| drop(metadata.insert(VERSION_KEY.into(), "3".into())));
    let err = Adapter::open(&path).err().unwrap().to_string();
    assert!(err.contains("format version 3; this trit reads version 2"), "{err}");
}

/// The adapter file at `path` rewritten by `edit`, which `Adapter::open` refuses: why.
fn refused(path: &Path, edit: impl FnOnce(&mut Vec<RawTensor>, &mut BTreeMap<String, String>)) -> String {
    rewrite(path, edit);
    Adapter::open(path).err().expect("adapter accepted").to_string()
}

/// Edit the LoRA settings in the `metadata` of an adapter file.
fn settings(metadata: &mut BTreeMap<String, String>, edit: impl FnOnce(&mut LoraConfig)) {
    let mut config = serde_json::from_str(&metadata[CONFIG_KEY]).unwrap();
    edit(&mut config);
    metadata.insert(CONFIG_KEY.into(), serde_json::to_string(&config).unwrap());
}

#[test]
fn adapter_files_whose_tensors_their_settings_do_not_describe_are_refused() {
    let dir = TempDir::new("adapter-settings");
    let model = adapt(&base(&dir), q_and_down());
    let path = dir.file("a.safetensors");
    let save = || save_adapter(&path, &model, DType::F32).unwrap();
    let q_a = "layers.0.self_attn.q_proj.lora_a";
    let q_b = "layers.0.self_attn.q_proj.lora_b";

    save();
    let err = refused(&path, |_, metadata| settings(metadata, |c| c.rank = 0));
    assert!(err.contains("LoRA settings of rank 0"), "{err}");
    // A rank above the largest is refused as it is read.
    save();
    let err = refused(&path, |_, metadata| settings(metadata, |c| c.rank = 1 << 40));
    assert!(err.contains("LoRA settings of rank 1099511627776; the rank is at most 65536"), "{err}");
    // Checked against the tensors, a rank no file holds allocates nothing.
    save();
    let err = refused(&path, |_, metadata| settings(metadata, |c| c.rank = LoraConfig::MAX_RANK));
    let expected = "tensor 'layers.0.mlp.down_proj.lora_a' has shape [2, 128], not [rank, in] of the rank 65536";
    assert!(err.contains(expected), "{err}");
    save();
    let err = refused(&path, |tensors, _| {
        let b = tensors.iter_mut().find(|t| t.name == q_b).unwrap();
        b.shape.reverse();
    });
    assert!(err.contains(&format!("tensor '{q_b}' has shape [2, 32], not [out, rank] of the rank 2")), "{err}");

    // Both factors of each adapted projection, and no other projection.
    save();
    let err = refused(&path, |tensors, _| tensors.retain(|t| t.name != q_b));
    assert!(err.contains(&format!("holds '{q_a}' but not '{q_b}'")), "{err}");
    save();
    let err = refused(&path, |tensors, _| {
        let q = tensors.iter().filter(|t| t.name.contains("layers.0.self_attn.q_proj."));
        let v: Vec<RawTensor> = q
            .map(|t| RawTensor { name: t.name.replace("q_proj", "v_proj"), dtype: t.dtype, shape: t.shape.clone(), bytes: t.bytes.clone() })
            .collect();
        tensors.extend(v);
    });
    let expected = "tensor 'layers.0.self_attn.v_proj.lora_a' adapts a projection that its LoRA settings \
                    (rank 2, alpha 4 on q_proj,down_proj) do not";
    assert!(err.contains(expected), "{err}");

    // Integer tensors are no adapter factors.
    save();
    let err = refused(&path, |tensors, _| {
        let a = tensors.iter_mut().find(|t| t.name == q_a).unwrap();
        (a.dtype, a.bytes) = (DType::Q8, vec![0; 64]);
    });
    assert!(err.contains(&format!("tensor '{q_a}' holds U8 values, not floating-point ones")), "{err}");
}

#[test]
fn adapters_short_of_a_projection_are_refused_even_to_builders_that_fill_gaps() {
    let dir = TempDir::new("adapter-short");
    let base = base(&dir);
    let path = dir.file("a.safetensors");
    save_adapter(&path, &adapt(&base, q_and_down()), DType::F32).unwrap();
    // Without both factors of a projection, the file holds an adapter that
    // its settings describe, but not on this model.
    let projection = "layers.1.mlp.down_proj";
    rewrite(&path, |tensors, _| tensors.retain(|t| !t.name.starts_with(projection)));
    let adapter = load_adapter(&path).unwrap();
    for (trainable, init) in [(false, false), (true, false), (false, true)] {
        let build = |source: &dyn TensorSource, cfg| {
            Transformer::build(cfg, &mut SourceBuilder::new(source).trainable_adapters(trainable).init_missing_adapters(init))
        };
        let err = adapter.build(&base, base.config().clone(), build).err().unwrap().to_string();
        let expected =
            format!("holds no tensor '{projection}.lora_a', which its LoRA settings (rank 2, alpha 4 on q_proj,down_proj) adapt");
        assert!(err.contains(&expected), "{trainable} {init}: {err}");
    }
}

/// Adapters of an adapter file, or of a fine-tune checkpoint to resume,
/// whose layer range starts past the last layer of the model are refused
/// naming the file once.
#[test]
fn adapters_of_layers_beyond_the_model_are_refused() {
    let dir = TempDir::new("adapter-layers");
    let base = base(&dir);
    let path = dir.file("a.safetensors");
    save_adapter(&path, &adapt(&base, q_and_down()), DType::F32).unwrap();
    rewrite(&path, |tensors, metadata| {
        settings(metadata, |c| c.layers = Some("5..".parse().unwrap()));
        tensors.retain(|t| t.name.starts_with("layers.1."));
        tensors.iter_mut().for_each(|t| t.name = t.name.replace("layers.1.", "layers.5."));
    });
    let refused = |err: String, origin: &str, path: &Path, layers: &str| {
        let expected = format!("{origin} {} adapts layers {layers}, beyond the 2 layers of this model", path.display());
        assert!(err.contains(&expected) && err.matches(&*path.display().to_string()).count() == 1, "{err}");
    };
    let build = |source: &dyn TensorSource, cfg| Transformer::build(cfg, &mut SourceBuilder::new(source));
    let err = load_adapter(&path).unwrap().build(&base, base.config().clone(), build).err().unwrap();
    refused(err.to_string(), "adapter", &path, "5..");

    // The fine-tune of a deeper model, resumed on this one.
    let lora = LoraConfig { layers: Some("3..".parse().unwrap()), ..q_and_down() };
    let deep = Transformer::new(TransformerConfig { num_layers: 4, lora: Some(lora), ..base.config().clone() }).unwrap();
    let ckpt = dir.file("deep.safetensors");
    Checkpoint::save(&ckpt, &deep, None, 0, None).unwrap();
    let opts = LoadOptions { resume: Some(ckpt.clone()), ..Default::default() };
    let err = crate::io::load_model(dir.file("base.safetensors"), &opts).err().unwrap();
    refused(err.to_string(), "checkpoint", &ckpt, "3..");
}

/// A fine-tune checkpoint whose targets name no projection of the base it
/// resumes on is named in the refusal.
#[test]
fn resumed_targets_of_no_projection_name_the_checkpoint() {
    let dir = TempDir::new("adapter-resume-targets");
    let base = base(&dir);
    let mut lora = q_and_down();
    lora.targets.push("nope".into());
    let model = Transformer::new(TransformerConfig { lora: Some(lora), ..base.config().clone() }).unwrap();
    let ckpt = dir.file("ft.safetensors");
    Checkpoint::save(&ckpt, &model, None, 0, None).unwrap();
    let opts = LoadOptions { resume: Some(ckpt.clone()), ..Default::default() };
    let err = crate::io::load_model(dir.file("base.safetensors"), &opts).err().unwrap().to_string();
    let named = format!("{}: LoRA target(s) [\"nope\"] match no projection", ckpt.display());
    assert!(err.contains(&named) && err.matches(&*ckpt.display().to_string()).count() == 1, "{err}");
}

/// A builder that keeps adapters as tensors to train initialises none, so
/// that only the configuration bounds: one of a huge rank fails for want of
/// its tensors, without allocating them.
#[test]
fn trainable_adapters_are_loaded_never_initialised() {
    let dir = TempDir::new("adapter-trainable");
    let base = base(&dir);
    let path = dir.file("a.safetensors");
    save_adapter(&path, &adapt(&base, q_and_down()), DType::F16).unwrap();
    let adapter = load_adapter(&path).unwrap();
    for trainable in [false, true] {
        let build = |source: &dyn TensorSource, cfg| Transformer::build(cfg, &mut SourceBuilder::new(source).trainable_adapters(trainable));
        let model = adapter.build(&base, base.config().clone(), build).unwrap();
        let params = model.parameter_names().into_iter().filter(|n| LoraConfig::is_adapter_param(n)).count();
        let buffers = model.named_buffers().into_iter().filter(|(n, _)| LoraConfig::is_adapter_param(n)).count();
        assert_eq!((params, buffers), if trainable { (8, 0) } else { (0, 8) });
    }

    let cfg = TransformerConfig { lora: Some(LoraConfig { rank: LoraConfig::MAX_RANK, ..q_and_down() }), ..base.config().clone() };
    let err = Transformer::build(cfg, &mut SourceBuilder::new(&base).trainable_adapters(true)).err().unwrap();
    assert!(matches!(&err, TritError::MissingTensor(name) if name.starts_with("layers.0.self_attn.q_proj.lora_a")), "{err}");
}

/// Fresh adapters of any settings replace those a base stores (as an
/// adapter file does), which LoRA settings alone keep or refuse. They need
/// LoRA settings, and so come with neither an adapter file nor a checkpoint
/// to resume.
#[test]
fn fresh_adapters_replace_those_of_the_base() {
    let dir = TempDir::new("adapter-fresh");
    let base = base(&dir);
    let tuned = dir.file("tuned.safetensors");
    Checkpoint::save(&tuned, &adapt(&base, q_and_down()), None, 0, None).unwrap();
    let load = |lora: Option<LoraConfig>, fresh_adapters| {
        crate::io::load_model(&tuned, &LoadOptions { lora, fresh_adapters, ..Default::default() }).map(|m| m.model)
    };
    let b_values = |model: &Transformer| -> Vec<f32> {
        model.named_parameters().into_iter().filter(|(name, _)| name.ends_with(LORA_B)).flat_map(|(_, b)| b.to_vec()).collect()
    };
    let other = LoraConfig { rank: 3, ..q_and_down() };
    let err = load(Some(other.clone()), false).err().unwrap().to_string();
    assert!(err.contains("already has trained LoRA adapters"), "{err}");
    assert!(b_values(&load(Some(q_and_down()), false).unwrap()).iter().any(|&b| b != 0.0), "the stored adapters are kept");

    for lora in [other, q_and_down()] {
        let model = load(Some(lora.clone()), true).unwrap();
        assert_eq!(model.config().lora.as_ref(), Some(&lora));
        assert_eq!(model.base_fingerprint(), adapt(&base, q_and_down()).base_fingerprint());
        let b = b_values(&model);
        assert!(!b.is_empty() && b.iter().all(|&b| b == 0.0), "{lora}: fresh adapters start at zero");
    }

    let path = dir.file("a.safetensors");
    save_adapter(&path, &adapt(&base, q_and_down()), DType::F32).unwrap();
    for opts in [
        LoadOptions { fresh_adapters: true, ..Default::default() },
        LoadOptions { fresh_adapters: true, adapter: Some(path.clone()), ..Default::default() },
        LoadOptions { fresh_adapters: true, resume: Some(tuned.clone()), ..Default::default() },
    ] {
        let err = crate::io::load_model(&tuned, &opts).err().unwrap().to_string();
        assert!(err.contains("fresh_adapters needs a LoRA config"), "{err}");
    }
}

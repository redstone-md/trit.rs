//! PrismML's `prism.hadamard.*` metadata: weights folded with a signed
//! Walsh–Hadamard rotation of their inputs (see [`crate::nn::Rotation`]).

use std::collections::{BTreeMap, BTreeSet};

use super::meta::MetaValue;
use super::names::tensor_name;
use super::GgufModel;
use crate::tensor::Tensor;
use crate::{Result, TritError};

const TOKEN_TABLE: &str = "token_embd.weight";
const OUTPUT: &str = "output.weight";
/// Weights of a layer (`blk.N.<kind>.weight`) whose module can rotate its inputs.
const KINDS: [&str; 10] =
    ["attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down", "ssm_out"];

/// The rotations folded into the weights of a file.
pub(super) struct Hadamard {
    pub(super) block: usize,
    /// The signs of every input width; empty if none are flipped.
    signs: BTreeMap<usize, Vec<f32>>,
    /// GGUF names of the rotated weights, the token table included.
    folded: BTreeSet<String>,
}

fn is_foldable(name: &str) -> bool {
    let kind = |rest: &str| Some(KINDS.contains(&rest.split_once('.')?.1.strip_suffix(".weight")?));
    name == OUTPUT || name.strip_prefix("blk.").and_then(kind) == Some(true)
}

impl Hadamard {
    /// The rotations that the metadata of `model` describes, if any, checked
    /// against its tensors: one that is misread changes every output silently.
    pub(super) fn read(model: &GgufModel) -> Result<Option<Self>> {
        const PREFIX: &str = "prism.hadamard.";
        if !model.metadata.keys().any(|k| k.starts_with(PREFIX)) {
            return Ok(None);
        }
        let error = |msg: String| TritError::config(format!("{PREFIX}{msg}")).at(&model.path);
        let get = |key: &str| model.metadata.get(&format!("{PREFIX}{key}"));
        let text = |key: &str| get(key).and_then(MetaValue::as_str).unwrap_or_default();
        let number = |key: &str| get(key).and_then(MetaValue::as_u64).ok_or_else(|| error(format!("{key} is missing")));
        fn array<T>(v: Option<&MetaValue>, item: impl Fn(&MetaValue) -> Option<T>) -> Option<Vec<T>> {
            match v {
                None => Some(Vec::new()),
                Some(MetaValue::Array(items)) => items.iter().map(item).collect(),
                Some(_) => None,
            }
        }
        let names = |key: &str| {
            array(get(key), |v| v.as_str().map(String::from)).ok_or_else(|| error(format!("{key} is not a list of tensor names")))
        };

        // Version 2 is version 1 with an output head tied to the rotated token table.
        let version = number("version")?;
        let tied = matches!(get("tied_output"), Some(MetaValue::Bool(true)));
        if !matches!((version, tied), (1, false) | (2, true)) {
            return Err(error(format!("version {version} with tied_output {tied} is not supported")));
        }
        for (key, value) in [("transform", "normalized-sylvester-walsh-hadamard"), ("axis", "input-last-dimension")] {
            if text(key) != value {
                return Err(error(format!("{key} '{}' is not supported", text(key))));
            }
        }
        let block = number("block_size")? as usize;
        if !block.is_power_of_two() {
            return Err(error(format!("block_size {block} is not a power of two")));
        }
        let (weights, tables) = (names("weight_names")?, names("inverse_weight_names")?);
        if let Some(name) = weights.iter().find(|n| !is_foldable(n)).or(tables.iter().find(|n| *n != TOKEN_TABLE)) {
            return Err(error(format!("rotation of '{name}' is not supported")));
        }
        let head = model.tensors.contains_key(OUTPUT);
        if if tied { head || tables.is_empty() } else { !head && !tables.is_empty() } {
            return Err(error(format!("version {version} does not match the output head and token table of the file")));
        }

        let mut signs = BTreeMap::new();
        match text("sign_mode") {
            "identity" => {}
            "explicit" => {
                let sizes = array(get("sign_widths"), MetaValue::as_u64);
                let values = array(get("sign_values"), MetaValue::as_f64);
                let (Some(sizes), Some(values)) = (sizes, values) else { return Err(error("signs are not numbers".into())) };
                let mut rest = &values[..];
                for size in sizes {
                    let vector = rest.split_at_checked(size as usize).ok_or_else(|| error("sign_values is too short".into()))?;
                    signs.insert(size as usize, vector.0.iter().map(|&s| s as f32).collect::<Vec<_>>());
                    rest = vector.1;
                }
                if signs.is_empty() || !rest.is_empty() || values.iter().any(|s| s.abs() != 1.0) {
                    return Err(error("sign_values must be 1 or -1, as many as sign_widths add up to".into()));
                }
            }
            other => return Err(error(format!("sign_mode '{other}' is not supported"))),
        }
        let folded: BTreeSet<String> = weights.into_iter().chain(tables).collect();
        for name in &folded {
            let width = model.tensors.get(name).map(|t| t.dims[0]).ok_or_else(|| error(format!("tensor '{name}' is missing")))?;
            if !width.is_multiple_of(block) || !signs.is_empty() && !signs.contains_key(&width) {
                return Err(error(format!("no rotation in blocks of {block} for the {width} inputs of '{name}'")));
            }
        }
        // The converter reorders the value heads of Gated DeltaNet, but not
        // the inputs of a folded ssm_out; it records that they differ.
        let heads = |key: &str| model.opt_u64(key).unwrap_or(0);
        let grouped = matches!(get("gdn_v_grouped"), Some(MetaValue::Bool(true)));
        if !grouped && heads("ssm.time_step_rank") != heads("ssm.group_count") && folded.iter().any(|n| n.ends_with(".ssm_out.weight")) {
            return Err(error("gdn_v_grouped must be set for folded ssm_out weights".into()));
        }
        Ok(Some(Self { block, signs, folded }))
    }
}

impl GgufModel {
    /// GGUF name of the weight of `module`, if it is folded with a rotation.
    fn folded_weight(&self, module: &str) -> Option<(&Hadamard, String)> {
        let h = self.hadamard.as_ref()?;
        let (name, _) = tensor_name(&self.arch, &format!("{module}.weight"))?;
        h.folded.contains(&name).then_some((h, name))
    }

    /// Whether the weight `name` (a trit parameter) is folded.
    pub(super) fn is_folded(&self, name: &str) -> bool {
        name.strip_suffix(".weight").is_some_and(|module| self.folded_weight(module).is_some())
    }

    /// The signs of the input rotation of `module`, if its weight is folded.
    pub(super) fn signs(&self, module: &str) -> Option<Tensor> {
        let (h, name) = self.folded_weight(module)?;
        let width = self.tensors[&name].dims[0];
        Some(Tensor::from_vec(h.signs.get(&width).cloned().unwrap_or_else(|| vec![1.0; width]), [width]))
    }
}

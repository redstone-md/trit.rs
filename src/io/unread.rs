//! Tensors that a model file holds and no parameter of the model reads.
//!
//! A checkpoint of an architecture that trit only half knows builds without
//! an error as long as every parameter is found: norms or biases left over
//! show that it computes something else.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::sync::Arc;

use super::TensorSource;
use crate::nn::RowTable;
use crate::quant::{CodebookMatrix, HalfMatrix, PackedTernary, Q8Matrix};
use crate::tensor::Tensor;
use crate::{bail, Result};

/// Most names in a message.
const LISTED: usize = 5;

/// A stored tensor that no parameter of the model reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unread {
    /// Its name in the file.
    pub name: String,
    /// Whether it belongs to the network that the model computes, not to
    /// another part of the file (the tower of another modality, a second copy
    /// of the weights in other names).
    pub in_decoder: bool,
}

/// A source that records the parameters requested from it.
pub(super) struct Recorded<'a> {
    source: &'a dyn TensorSource,
    requested: RefCell<BTreeSet<String>>,
}

impl<'a> Recorded<'a> {
    pub(super) fn new(source: &'a dyn TensorSource) -> Self {
        Self { source, requested: RefCell::default() }
    }

    /// `name`, recorded, for the source to look up.
    fn record<'n>(&self, name: &'n str) -> &'n str {
        if !self.requested.borrow().contains(name) {
            self.requested.borrow_mut().insert(name.to_string());
        }
        name
    }

    /// After building a model: fail when the source holds a tensor that must
    /// change the outputs of the model, and warn about any other that the
    /// model does not use.
    pub(super) fn check(&self) -> Result<()> {
        let unread = self.source.unread(&self.requested.borrow());
        let origin = self.source.describe();
        let essential: Vec<_> =
            unread.iter().filter(|u| u.in_decoder).filter_map(|u| Some((u.name.as_str(), essential(&u.name)?))).collect();
        if let Some(&(_, kind)) = essential.first() {
            let same: Vec<&str> = essential.iter().filter(|(_, k)| *k == kind).map(|(n, _)| *n).collect();
            bail!(
                Config,
                "{origin} holds {kind} that trit does not use for this architecture: {}; the outputs of the model would be wrong",
                list(&same)
            );
        }
        if !unread.is_empty() {
            let names: Vec<&str> = unread.iter().map(|u| u.name.as_str()).collect();
            eprintln!("warning: {origin} holds tensors that trit does not use: {}", list(&names));
        }
        Ok(())
    }
}

/// The first [`LISTED`] of `names` and how many follow.
fn list(names: &[&str]) -> String {
    let shown = names[..names.len().min(LISTED)].join(", ");
    match names.len().saturating_sub(LISTED) {
        0 => shown,
        more => format!("{shown} and {more} more"),
    }
}

/// What the tensor stored as `name` is, if a model that has it computes
/// something else without it.
fn essential(name: &str) -> Option<&'static str> {
    let norm = |part: &str| part.contains("norm") || part.ends_with("_ln") || part.starts_with("ln_");
    if name.split('.').any(norm) {
        Some("normalisation layers")
    } else if name.ends_with("bias") {
        // With the correction bias of an expert router (`e_score_correction_bias`).
        Some("biases")
    } else if name.starts_with("rope_f") {
        // llama.cpp: `rope_freqs`, `rope_factors_long`, `rope_factors_short`.
        Some("RoPE scaling factors")
    } else {
        None
    }
}

impl TensorSource for Recorded<'_> {
    fn describe(&self) -> String {
        self.source.describe()
    }

    fn dense(&self, name: &str) -> Option<Result<Tensor>> {
        self.source.dense(self.record(name))
    }

    fn half(&self, name: &str) -> Option<Result<HalfMatrix>> {
        self.source.half(self.record(name))
    }

    fn packed(&self, name: &str) -> Option<Result<PackedTernary>> {
        self.source.packed(self.record(name))
    }

    fn q8(&self, name: &str) -> Option<Result<Q8Matrix>> {
        self.source.q8(self.record(name))
    }

    fn codebook(&self, name: &str) -> Option<Result<CodebookMatrix>> {
        self.source.codebook(self.record(name))
    }

    fn table(&self, name: &str) -> Option<Result<Arc<dyn RowTable>>> {
        self.source.table(self.record(name))
    }

    fn unread(&self, requested: &BTreeSet<String>) -> Vec<Unread> {
        self.source.unread(requested)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensors_that_change_the_outputs_are_recognised() {
        for name in [
            "blk.0.attn_sub_norm.weight",
            "model.layers.0.mlp.ffn_layernorm.weight",
            "model.layers.3.self_attn.inner_attn_ln.weight",
            "transformer.h.0.ln_1.weight",
            "blk.2.ffn_up.bias",
            "model.layers.1.mlp.gate.e_score_correction_bias",
            "rope_freqs.weight",
            "rope_factors_long.weight",
        ] {
            assert!(essential(name).is_some(), "{name}");
        }
        for name in ["model.layers.0.mlp.biases", "vision.tower.weight", "blk.0.attn_rot_embd.weight", "bias.weight"] {
            assert!(essential(name).is_none(), "{name}");
        }
        assert_eq!(list(&["a", "b"]), "a, b");
        assert_eq!(list(&["a", "b", "c", "d", "e", "f", "g"]), "a, b, c, d, e and 2 more");
    }
}

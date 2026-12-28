//! Which tensors of a HuggingFace directory a model leaves unread.

use std::collections::{BTreeSet, HashSet};

use super::{bitnet, HfModel, VISION_PREFIXES};
use crate::io::Unread;
use crate::models::names::LM_HEAD;

/// Tensors stored next to `<base>.weight` that belong to its encoding, beside
/// those of packed BitNet weights: MLX and FP8 scales.
const COMPANIONS: [&str; 3] = ["scales", "biases", "weight_scale_inv"];
/// Words in the names of modules for other modalities.
const MODALITIES: [&str; 5] = ["vision", "visual", "audio", "image", "projector"];
/// Weights of a Gemma 4 layer that takes its keys and values from another one.
const SHARED_KV: [&str; 3] = ["self_attn.k_proj.", "self_attn.v_proj.", "self_attn.k_norm."];

impl HfModel {
    /// See [`crate::io::TensorSource::unread`].
    pub(super) fn unread_tensors(&self, requested: &BTreeSet<String>) -> Vec<Unread> {
        let read: HashSet<String> = requested.iter().filter_map(|name| Some(self.locate(name)?.1)).collect();
        let mut unread: Vec<Unread> = self
            .index
            .keys()
            .filter(|name| !read.contains(*name))
            .filter_map(|name| Some(Unread { name: name.clone(), in_decoder: self.in_decoder(name, &read)? }))
            .collect();
        unread.sort_unstable_by(|a, b| a.name.cmp(&b.name));
        unread
    }

    /// Whether the unread tensor `name` belongs to the decoder, or `None` if
    /// it is redundant or belongs to a part that was left out knowingly.
    fn in_decoder(&self, name: &str, read: &HashSet<String>) -> Option<bool> {
        let companion = |base: &str, kind: &str| {
            let known = COMPANIONS.contains(&kind) || kind == bitnet::SCALE && self.bitnet.is_some();
            known && read.contains(&format!("{base}.weight"))
        };
        if name.rsplit_once('.').is_some_and(|(base, kind)| companion(base, kind))
            || name.ends_with("rotary_emb.inv_freq")
            || name.split('.').any(|part| part == "mtp" || part.starts_with("mtp_"))
        {
            return None;
        }
        if let Some(prefix) = VISION_PREFIXES.iter().find(|p| name.starts_with(**p)) {
            // A tower that is not loaded (`no_vision`) is left out as a whole.
            return read.iter().any(|n| n.starts_with(prefix)).then_some(true);
        }
        if name.strip_prefix(&self.head_prefix).is_some_and(|n| n.starts_with(LM_HEAD)) {
            // The copy of a tied token table.
            return (!self.config.tie_embeddings || name.ends_with(".bias")).then_some(true);
        }
        let Some(name) = name.strip_prefix(&self.model_prefix) else { return Some(false) };
        let Some((layer, leaf)) = name.strip_prefix("layers.").and_then(|n| n.split_once('.')) else {
            return Some(!MODALITIES.iter().any(|m| name.contains(m)));
        };
        layer.parse().map_or(Some(true), |layer| self.in_layer(layer, leaf))
    }

    /// [`Self::in_decoder`] of the tensor `leaf` of a decoder layer.
    fn in_layer(&self, layer: usize, leaf: &str) -> Option<bool> {
        let c = &self.config;
        let shares_kv = layer < c.num_layers && layer >= c.num_layers.saturating_sub(c.kv_shared_layers);
        let shares_indices = c.indexer_types.as_ref().is_some_and(|computes| computes.get(layer) == Some(&false));
        let redundant = (c.num_layers..c.num_layers.saturating_add(self.prediction_layers)).contains(&layer)
            || shares_kv && SHARED_KV.iter().any(|w| leaf.starts_with(w))
            || shares_indices && leaf.starts_with("self_attn.indexer.")
            || c.hadamard_block.is_some() && leaf.ends_with(".signs");
        // Layers after those that the configuration counts are not computed.
        (!redundant).then_some(layer < c.num_layers)
    }
}

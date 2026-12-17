//! The fingerprint of the base model under the LoRA adapters: of the values
//! its weights compute with, however they are stored.

use std::hash::{Hash, Hasher};
use std::sync::RwLockReadGuard;

use super::names::MTP;
use super::{Transformer, VISUAL};
use crate::improve::derive_seed;
use crate::models::TransformerConfig;
use crate::nn::{Buffer, LoraConfig, Module, ParamKind};
use crate::quant::{absmean_scale, fake_quantize};
use crate::storage::Fnv64;

/// Values sampled from every weight. Another base model, or a fine-tune of
/// this one, differs in almost every value of the weights it changes, so a
/// few dozen per weight tell it apart, at no cost next to loading.
const SAMPLES: usize = 64;

impl Transformer {
    /// A hash of the configuration and of samples of the weights of the
    /// model under its LoRA adapters: the adapter tensors and settings are
    /// left out, and so are the parts that loading may leave out (the
    /// vision tower and the multi-token prediction head). Adapter files
    /// record the base fingerprint of the model they were trained on, and
    /// apply to no other.
    ///
    /// Every weight counts with its name, its shape and [`SAMPLES`] of the
    /// values the forward pass computes with, at fixed positions: packed
    /// ternary weights times their scales, latent ones quantised as the
    /// forward pass quantises them, 16-bit and 8-bit values decoded. So a
    /// lossless conversion keeps the fingerprint (16-bit values widened to
    /// `f32`, a checkpoint exported to `.trit` with its dense values kept),
    /// and one that changes the values (an 8-bit head, `bf16` rounded to
    /// `f16`) changes it, unlike [`Self::fingerprint`], which hashes stored
    /// bytes.
    pub fn base_fingerprint(&self) -> u64 {
        let config = TransformerConfig { lora: None, vision: None, mtp_layers: 0, ..self.config.clone() };
        let optional = [VISUAL, MTP].map(|part| format!("{part}."));
        let keep = |name: &str| !LoraConfig::is_adapter_param(name) && !optional.iter().any(|p| name.starts_with(p));
        let (buffers, params) = (self.named_buffers(), self.named_params());
        let stored = buffers.iter().filter(|(name, _)| keep(name)).map(|(name, b)| (name, b.shape().to_vec(), Values::Stored(b)));
        let held =
            params.iter().filter(|p| keep(&p.name)).map(|p| (&p.name, p.tensor.dims().to_vec(), Values::of(p.kind, p.tensor.data())));
        let mut weights: Vec<_> = stored.chain(held).collect();
        weights.sort_by(|a, b| a.0.cmp(b.0));

        let mut h = Fnv64::default();
        serde_json::to_string(&config).expect("configs serialize").hash(&mut h);
        for (name, dims, values) in &weights {
            (name, dims).hash(&mut h);
            for index in sample_indices(dims.iter().product()) {
                let v = values.get(index);
                // Zero has two encodings, which conversions need not keep.
                (if v == 0.0 { 0 } else { v.to_bits() }).hash(&mut h);
            }
        }
        h.finish()
    }
}

/// The values of a weight as the forward pass computes with them.
enum Values<'a> {
    /// Frozen storage, decoded.
    Stored(&'a Buffer),
    /// A floating-point tensor, as it is.
    Dense(RwLockReadGuard<'a, Vec<f32>>),
    /// Latent ternary weights, quantised with their absmean scale.
    Latent(RwLockReadGuard<'a, Vec<f32>>, f32),
}

impl<'a> Values<'a> {
    /// The values of a parameter of `kind`.
    fn of(kind: ParamKind, data: RwLockReadGuard<'a, Vec<f32>>) -> Self {
        match kind {
            ParamKind::Dense => Self::Dense(data),
            ParamKind::Ternary => {
                let scale = absmean_scale(&data);
                Self::Latent(data, scale)
            }
        }
    }

    /// The value at row-major `index`.
    fn get(&self, index: usize) -> f32 {
        match self {
            Self::Stored(b) => b.value(index),
            Self::Dense(v) => v[index],
            Self::Latent(v, scale) => fake_quantize(v[index], *scale),
        }
    }
}

/// Row-major indices of the values sampled from a weight of `len` values:
/// all of a small weight, else [`SAMPLES`] spread over its rows and
/// columns alike by a fixed sequence.
fn sample_indices(len: usize) -> impl Iterator<Item = usize> {
    let all = len <= SAMPLES;
    (0..len.min(SAMPLES)).map(move |k| if all { k } else { (derive_seed(len as u64, &[k as u64]) % len as u64) as usize })
}

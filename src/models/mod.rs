//! Model architectures.

mod config;
mod deltanet;
mod kv_cache;
mod mla;
mod moe;
mod mtp;
mod selection;
mod transformer;
mod vision;

pub use config::{
    preset_names, swiglu_hidden, ActivationKind, AttentionOverride, HyperConnectionConfig, IndexerConfig, LayerAttention,
    LinearAttentionConfig, LinearKind, MlaConfig, MoeConfig, NgramConfig, PerLayerInputs, Routing, TransformerConfig, PRESETS,
};
pub use deltanet::{DeltaRule, GatedDeltaNet, KimiDeltaAttention};
pub use kv_cache::{AttentionKv, CacheShape, CacheState, KvCache, LayerCache, LayerState, LinearState, NgramState, SharedKv, StateLayout};
pub use mla::Mla;
pub use moe::MoeMlp;
pub use mtp::MtpHead;
pub use transformer::{names, Attention, Block, FeedForward, Mlp, Transformer};
pub use vision::{names as vision_names, VisionActivation, VisionConfig, VisionModel};

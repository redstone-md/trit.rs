//! Multi-token prediction head (Qwen3.5's `mtp.*`, after DeepSeek-V3).
//!
//! From the model's final hidden state `h_p` at position `p` and the token
//! `t_{p+1}` that follows it, the head predicts `t_{p+2}`:
//! `fc([enorm(embed(t_{p+1})), hnorm(h_p)])` runs through its own
//! full-attention decoder layer(s), with their own KV cache, and a final
//! norm; the model's embedding table and output head are shared. The
//! head's output can stand in for `h_{p+1}` to predict further ahead, which
//! is how speculative decoding guesses several tokens with it
//! ([`crate::inference::speculative`]).

use super::config::TransformerConfig;
use super::kv_cache::KvCache;
use super::transformer::names::{FC, LAYERS, NORM, PRE_FC_NORM_EMBEDDING, PRE_FC_NORM_HIDDEN};
use super::transformer::{forward_blocks, Block, LayerFactory, Pass, INIT_STD};
use crate::nn::{join_path, Forward, Module, ModuleList, ParamBuilder, Positions, Projection, ProjectionKind, RMSNorm};
use crate::tensor::Tensor;
use crate::Result;

/// The layers and projections of a multi-token prediction head.
pub struct MtpHead {
    fc: Box<dyn Projection>,
    pre_fc_norm_embedding: RMSNorm,
    pre_fc_norm_hidden: RMSNorm,
    layers: ModuleList<Block>,
    norm: RMSNorm,
}

impl MtpHead {
    /// Build the head at `path` for a model configured by `cfg` (its
    /// [`TransformerConfig::mtp_config`] shapes the layers).
    pub(super) fn build(cfg: &TransformerConfig, builder: &mut dyn ParamBuilder, path: &str) -> Result<Self> {
        let cfg = cfg.mtp_config();
        let h = cfg.hidden_size;
        let mut f = LayerFactory { cfg: &cfg, builder };
        let layers = join_path(path, LAYERS);
        Ok(Self {
            fc: f.projection(&join_path(path, FC), 2 * h, h, ProjectionKind::Dense, INIT_STD)?,
            pre_fc_norm_embedding: f.norm(&join_path(path, PRE_FC_NORM_EMBEDDING))?,
            pre_fc_norm_hidden: f.norm(&join_path(path, PRE_FC_NORM_HIDDEN))?,
            layers: ModuleList(
                (0..cfg.num_layers).map(|i| Block::build(&mut f, &join_path(&layers, &i.to_string()), i)).collect::<Result<_>>()?,
            ),
            norm: f.norm(&join_path(path, NORM))?,
        })
    }

    /// Output hidden states `[B, T, H]` of the pairs of next-token embeddings
    /// `embedded` and model hidden states `hidden` (`[B, T, H]` each).
    pub(super) fn forward(
        &self,
        embedded: &Tensor,
        hidden: &Tensor,
        ropes: super::transformer::Ropes<'_>,
        positions: &Positions<'_>,
        cache: Option<&mut KvCache>,
    ) -> Tensor {
        let x = Tensor::cat(&[self.pre_fc_norm_embedding.forward(embedded), self.pre_fc_norm_hidden.forward(hidden)], -1);
        self.norm.forward(&forward_blocks(&self.layers, 1, self.fc.forward(&x), ropes, positions, cache, Pass::default()))
    }
}

impl Module for MtpHead {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            (FC.into(), self.fc.as_ref() as &dyn Module),
            (PRE_FC_NORM_EMBEDDING.into(), &self.pre_fc_norm_embedding),
            (PRE_FC_NORM_HIDDEN.into(), &self.pre_fc_norm_hidden),
            (LAYERS.into(), &self.layers),
            (NORM.into(), &self.norm),
        ]
    }
}

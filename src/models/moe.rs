//! Mixture-of-experts feed-forward layer (Qwen3-MoE, Maple).
//!
//! A dense router scores every expert per token; the `k` best experts (softmax
//! probabilities, optionally renormalised over the chosen ones) are evaluated
//! and their outputs mixed. With packed ternary experts the gate/up
//! projections of all chosen experts run in one parallel kernel pass and the
//! down projections in a second, so a decoded token costs two thread-pool
//! round trips per layer however many experts it activates.

use std::sync::Arc;

use super::config::MoeConfig;
use super::transformer::{LayerFactory, Mlp};
use crate::kernels::softmax::softmax_inplace;
use crate::kernels::ternary::{matmul_i8_grouped, QuantizedRows};
use crate::nn::{join_path, Forward, Module, Projection, ProjectionKind};
use crate::quant::{ActQuant, PackedTernary};
use crate::tensor::{will_record, Tensor};
use crate::Result;

/// Router name inside the MLP (HuggingFace `mlp.gate`).
pub const ROUTER: &str = "gate";
/// Expert list name inside the MLP (HuggingFace `mlp.experts.<i>`).
pub const EXPERTS: &str = "experts";

/// Routed SwiGLU experts.
pub struct MoeMlp {
    router: Box<dyn Projection>,
    experts: Vec<Mlp>,
    top_k: usize,
    normalize: bool,
}

/// Tokens routed to one expert: their rows in the input and mixing weights.
#[derive(Default, Clone)]
struct Assignment {
    rows: Vec<usize>,
    weights: Vec<f32>,
}

impl MoeMlp {
    pub(super) fn build(f: &mut LayerFactory<'_>, path: &str, cfg: &MoeConfig) -> Result<Self> {
        let h = f.cfg.hidden_size;
        let router = f.projection(&join_path(path, ROUTER), h, cfg.num_experts, ProjectionKind::Dense, 0.02)?;
        let experts = (0..cfg.num_experts)
            .map(|e| Mlp::build(f, &join_path(&join_path(path, EXPERTS), &e.to_string()), cfg.expert_intermediate_size))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { router, experts, top_k: cfg.experts_per_token, normalize: cfg.normalize_weights })
    }

    /// Route every token: softmax over all experts, keep the `top_k` best.
    fn route(&self, x: &Tensor) -> Vec<Assignment> {
        let logits = self.router.forward(x).to_vec();
        let mut routes = vec![Assignment::default(); self.experts.len()];
        let mut order: Vec<usize> = (0..self.experts.len()).collect();
        for (row, probs) in logits.chunks(self.experts.len()).enumerate() {
            let mut probs = probs.to_vec();
            softmax_inplace(&mut probs);
            // Stable descending order, so ties pick the lower index like `torch.topk`.
            order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
            let chosen = &order[..self.top_k];
            let total: f32 = if self.normalize { chosen.iter().map(|&e| probs[e]).sum::<f32>() + 1e-20 } else { 1.0 };
            for &e in chosen {
                routes[e].rows.push(row);
                routes[e].weights.push(probs[e] / total);
            }
        }
        routes
    }

    /// Rows `rows` of the `[tokens, h]` buffer `x`.
    fn gather(x: &[f32], h: usize, rows: &[usize]) -> Vec<f32> {
        rows.iter().flat_map(|&r| &x[r * h..(r + 1) * h]).copied().collect()
    }

    /// Outputs of every expert with tokens, `[tokens_e, h]` each, through
    /// grouped packed kernels; `None` unless all experts are packed alike.
    fn packed_outputs(&self, x: &[f32], h: usize, routes: &[Assignment]) -> Option<Vec<(usize, Vec<f32>)>> {
        let active: Vec<usize> = (0..self.experts.len()).filter(|&e| !routes[e].rows.is_empty()).collect();
        let packed: Vec<[(&Arc<PackedTernary>, ActQuant); 3]> = active.iter().map(|&e| self.experts[e].packed()).collect::<Option<_>>()?;
        let mode = packed.first()?[0].1;
        if packed.iter().any(|p| p[0].1 != mode) {
            return None;
        }
        let inputs: Vec<QuantizedRows> =
            active.iter().map(|&e| QuantizedRows::quantize_with(&Self::gather(x, h, &routes[e].rows), h, mode)).collect();
        let gate_up: Vec<(&QuantizedRows, &PackedTernary)> =
            inputs.iter().zip(&packed).flat_map(|(q, p)| [(q, p[0].0.as_ref()), (q, p[1].0.as_ref())]).collect();
        let projected = matmul_i8_grouped(&gate_up);
        let hidden: Vec<QuantizedRows> = projected
            .chunks(2)
            .zip(&active)
            .zip(&packed)
            .map(|((gu, &e), p)| {
                let clamp = self.experts[e].clamp();
                let act: Vec<f32> = gu[0].iter().zip(&gu[1]).map(|(&g, &u)| Mlp::activate(clamp, g, u)).collect();
                QuantizedRows::quantize_with(&act, p[2].0.cols(), mode)
            })
            .collect();
        let down: Vec<(&QuantizedRows, &PackedTernary)> = hidden.iter().zip(&packed).map(|(q, p)| (q, p[2].0.as_ref())).collect();
        Some(active.into_iter().zip(matmul_i8_grouped(&down)).collect())
    }
}

impl Module for MoeMlp {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        let mut children = vec![(ROUTER.to_string(), self.router.as_ref() as &dyn Module)];
        children.extend(self.experts.iter().enumerate().map(|(e, m)| (join_path(EXPERTS, &e.to_string()), m as &dyn Module)));
        children
    }
}

impl Forward for MoeMlp {
    /// Inference only: routing is not differentiable here.
    fn forward(&self, x: &Tensor) -> Tensor {
        assert!(!will_record([x]), "mixture-of-experts layers support inference only");
        let h = x.size(-1);
        let xd = x.to_vec();
        let routes = self.route(x);
        let outputs = self.packed_outputs(&xd, h, &routes).unwrap_or_else(|| {
            (0..self.experts.len())
                .filter(|&e| !routes[e].rows.is_empty())
                .map(|e| {
                    let rows = Self::gather(&xd, h, &routes[e].rows);
                    (e, self.experts[e].forward(&Tensor::from_vec(rows, [routes[e].rows.len(), h])).to_vec())
                })
                .collect()
        });
        let mut out = vec![0.0; xd.len()];
        for (e, y) in outputs {
            for ((&row, &w), yr) in routes[e].rows.iter().zip(&routes[e].weights).zip(y.chunks(h)) {
                out[row * h..(row + 1) * h].iter_mut().zip(yr).for_each(|(o, &v)| *o += w * v);
            }
        }
        Tensor::from_vec(out, x.shape().clone())
    }
}

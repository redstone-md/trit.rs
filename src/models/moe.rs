//! Mixture-of-experts feed-forward layer (Qwen3-MoE, Maple, DeepSeek/GLM-style).
//!
//! A dense router scores every expert per token; the `k` best experts (softmax
//! probabilities, optionally renormalised over the chosen ones) are evaluated
//! and their outputs mixed. With packed ternary experts the gate/up
//! projections of all chosen experts run in one parallel kernel pass and the
//! down projections in a second, so a decoded token costs two thread-pool
//! round trips per layer however many experts it activates (with the `gpu`
//! feature, experts large enough for the GPU take one submission per pass).

use std::sync::Arc;

use rayon::prelude::*;

use super::config::MoeConfig;
use super::transformer::{LayerFactory, Mlp};
use crate::kernels::codebook;
use crate::kernels::softmax::softmax_inplace;
use crate::kernels::ternary::{matmul_i8_routed, QuantizedRows};
use crate::nn::{join_path, Forward, Init, Module, Projection, ProjectionKind};
use crate::quant::{ActQuant, CodebookMatrix, PackedTernary};
use crate::storage::{ByteStorage, Load};
use crate::tensor::{will_record, Tensor};
use crate::Result;

/// Router name inside the MLP (HuggingFace `mlp.gate`).
pub const ROUTER: &str = "gate";
/// Expert list name inside the MLP (HuggingFace `mlp.experts.<i>`).
pub const EXPERTS: &str = "experts";
/// Aux-loss-free load balancing bias of sigmoid routers (DeepSeek/GLM
/// `mlp.gate.e_score_correction_bias`).
pub const CORRECTION_BIAS: &str = "e_score_correction_bias";
/// Always-on shared expert (DeepSeek/GLM `mlp.shared_experts`).
pub const SHARED_EXPERTS: &str = "shared_experts";

/// Experts of a model that does not fit in memory loaded and computed with at
/// a time: all of those of a long prompt would take gigabytes.
const LOADED_AT_ONCE: usize = 32;

/// Routed experts plus an optional shared one.
pub struct MoeMlp {
    /// Experts per selection group and how many groups may activate (0: unrestricted).
    group_size: usize,
    topk_group: usize,
    router: Box<dyn Projection>,
    /// Load-balancing bias `[num_experts]` of sigmoid routers (not applied to weights).
    bias: Option<Tensor>,
    experts: Vec<Mlp>,
    shared: Option<Mlp>,
    top_k: usize,
    normalize: bool,
    routing: super::config::Routing,
    scaling: f32,
}

/// Expert weights whose products run in one parallel pass on int8 activations.
trait ExpertWeight: Send + Sync {
    fn products(pairs: &[(&QuantizedRows, &Arc<Self>)]) -> Vec<Vec<f32>>;

    /// Whether these are weights of a model that does not fit in memory, so
    /// that most chosen experts are on the disk.
    fn outgrows_memory(&self) -> bool;

    /// Start to load `weights` of such a model, the first ones first; the
    /// functions returned wait for one each.
    fn load<'a>(weights: &[&'a Arc<Self>]) -> Vec<Pending<'a, Self>>;
}

/// Waits for weights on their way into memory.
type Pending<'a, W> = Box<dyn FnOnce() -> Arc<W> + 'a>;

impl ExpertWeight for PackedTernary {
    fn products(pairs: &[(&QuantizedRows, &Arc<Self>)]) -> Vec<Vec<f32>> {
        matmul_i8_routed(pairs)
    }

    fn outgrows_memory(&self) -> bool {
        self.storage().outgrows_memory()
    }

    /// The matrices themselves: the GPU knows them by their identity.
    fn load<'a>(weights: &[&'a Arc<Self>]) -> Vec<Pending<'a, Self>> {
        weights.par_iter().for_each(|w| w.read_ahead());
        weights.iter().map(|&w| -> Pending<'a, Self> { Box::new(move || w.clone()) }).collect()
    }
}

impl ExpertWeight for CodebookMatrix {
    fn products(pairs: &[(&QuantizedRows, &Arc<Self>)]) -> Vec<Vec<f32>> {
        codebook::matmul_grouped(pairs)
    }

    fn outgrows_memory(&self) -> bool {
        self.storage().outgrows_memory()
    }

    fn load<'a>(weights: &[&'a Arc<Self>]) -> Vec<Pending<'a, Self>> {
        let loads = ByteStorage::load(&weights.iter().map(|w| w.storage()).collect::<Vec<_>>());
        let pending = |(&w, load): (&&'a Arc<Self>, Load<'a>)| -> Pending<'a, Self> { Box::new(move || Arc::new(w.over(load.wait()))) };
        weights.iter().zip(loads).map(pending).collect()
    }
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
        let bias = match cfg.routing {
            super::config::Routing::Sigmoid => {
                Some(f.builder.tensor(&join_path(&join_path(path, ROUTER), CORRECTION_BIAS), &[cfg.num_experts], Init::Zeros)?)
            }
            super::config::Routing::Softmax => None,
        };
        let experts = (0..cfg.num_experts)
            .map(|e| Mlp::build(f, &join_path(&join_path(path, EXPERTS), &e.to_string()), cfg.expert_intermediate_size))
            .collect::<Result<Vec<_>>>()?;
        let shared = (cfg.shared_intermediate_size > 0)
            .then(|| Mlp::build(f, &join_path(path, SHARED_EXPERTS), cfg.shared_intermediate_size))
            .transpose()?;
        Ok(Self {
            router,
            bias,
            experts,
            shared,
            top_k: cfg.experts_per_token,
            normalize: cfg.normalize_weights,
            routing: cfg.routing,
            scaling: cfg.routed_scaling_factor,
            group_size: if cfg.n_group > 1 && cfg.topk_group > 0 { cfg.num_experts / cfg.n_group } else { 0 },
            topk_group: if cfg.n_group > 1 && cfg.topk_group > 0 { cfg.topk_group.min(cfg.n_group) } else { 0 },
        })
    }

    /// Route every token: softmax probabilities, or sigmoid scores ranked
    /// with the correction bias but weighted without it (DeepSeek/GLM).
    fn route(&self, x: &Tensor) -> Vec<Assignment> {
        use super::config::Routing;
        let logits = self.router.forward(x).to_vec();
        let mut routes = vec![Assignment::default(); self.experts.len()];
        let mut order: Vec<usize> = (0..self.experts.len()).collect();
        let bias = self.bias.as_ref().map(|b| b.data());
        let bias = bias.as_deref();
        for (row, probs) in logits.chunks(self.experts.len()).enumerate() {
            let mut probs = probs.to_vec();
            match self.routing {
                Routing::Softmax => {
                    softmax_inplace(&mut probs);
                    self.pick(&probs, &probs, &mut order, row, &mut routes);
                }
                Routing::Sigmoid => {
                    for p in probs.iter_mut() {
                        *p = 1.0 / (1.0 + (-*p).exp());
                    }
                    let ranked: Vec<f32> = match bias {
                        Some(b) => probs.iter().zip(b.iter()).map(|(&p, &bias)| p + bias).collect(),
                        None => probs.clone(),
                    };
                    self.pick(&probs, &ranked, &mut order, row, &mut routes);
                }
            }
        }
        routes
    }

    /// Keep the `top_k` experts of one token: `weights` are the mixing
    /// weights, `ranked` the scores they are picked by.
    fn pick(&self, weights: &[f32], ranked: &[f32], order: &mut [usize], row: usize, routes: &mut [Assignment]) {
        // Stable descending order, so ties pick the lower index like `torch.topk`.
        order.sort_by(|&a, &b| ranked[b].total_cmp(&ranked[a]).then(a.cmp(&b)));
        // Group-limited routing (DeepSeek-V3/GLM-5): only the `topk_group` best
        // groups may activate, scored by the sum of their two best experts.
        if let Some(groups) = order.len().checked_div(self.group_size) {
            let mut scores = vec![0f32; groups];
            for (g, gs) in scores.iter_mut().enumerate() {
                // Groups are index ranges of the experts, not rank positions.
                let mut best = [0f32; 2];
                for &r in &ranked[g * self.group_size..(g + 1) * self.group_size] {
                    if r > best[0] {
                        best = [r, best[0]];
                    } else if r > best[1] {
                        best[1] = r;
                    }
                }
                *gs = best[0] + best[1];
            }
            let mut gorder: Vec<usize> = (0..groups).collect();
            gorder.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
            let mut allowed = vec![false; groups];
            for &g in &gorder[..self.topk_group] {
                allowed[g] = true;
            }
            let filtered: Vec<usize> = order.iter().copied().filter(|e| allowed[e / self.group_size]).collect();
            return self.assign(&filtered, weights, row, routes);
        }
        let chosen: &[usize] = order;
        self.assign(chosen, weights, row, routes)
    }

    fn assign(&self, chosen: &[usize], weights: &[f32], row: usize, routes: &mut [Assignment]) {
        let chosen = &chosen[..self.top_k];
        let total: f32 = if self.normalize { chosen.iter().map(|&e| weights[e]).sum::<f32>() + 1e-20 } else { 1.0 };
        for &e in chosen {
            routes[e].rows.push(row);
            routes[e].weights.push(weights[e] / total * self.scaling);
        }
    }

    /// Rows `rows` of the `[tokens, h]` buffer `x`.
    fn gather(x: &[f32], h: usize, rows: &[usize]) -> Vec<f32> {
        rows.iter().flat_map(|&r| &x[r * h..(r + 1) * h]).copied().collect()
    }

    /// Outputs of every expert with tokens, `[tokens_e, h]` each, through
    /// grouped kernels; `None` unless all experts are stored alike.
    fn grouped_outputs(&self, x: &[f32], h: usize, routes: &[Assignment]) -> Option<Vec<(usize, Vec<f32>)>> {
        let active: Vec<usize> = (0..self.experts.len()).filter(|&e| !routes[e].rows.is_empty()).collect();
        if let Some(weights) = active.iter().map(|&e| self.experts[e].codebooks()).collect::<Option<Vec<_>>>() {
            return Some(self.outputs_of(x, h, routes, &active, &weights, codebook::ACTIVATIONS));
        }
        let packed: Vec<[(&Arc<PackedTernary>, ActQuant); 3]> = active.iter().map(|&e| self.experts[e].packed()).collect::<Option<_>>()?;
        let mode = packed.first()?[0].1;
        if packed.iter().any(|p| p[0].1 != mode) {
            return None;
        }
        let weights: Vec<_> = packed.iter().map(|p| p.map(|(w, _)| w)).collect();
        Some(self.outputs_of(x, h, routes, &active, &weights, mode))
    }

    /// Outputs of the experts `active` with the given gate, up and down
    /// weights, on activations quantised as `mode`. Those of a model that
    /// does not fit in memory are loaded for it, a limited number at a time.
    fn outputs_of<W: ExpertWeight>(
        &self,
        x: &[f32],
        h: usize,
        routes: &[Assignment],
        active: &[usize],
        weights: &[[&Arc<W>; 3]],
        mode: ActQuant,
    ) -> Vec<(usize, Vec<f32>)> {
        if !weights.first().is_some_and(|w| w[0].outgrows_memory()) {
            let gate_up: Vec<_> = weights.iter().map(|w| [w[0], w[1]]).collect();
            return self.outputs_with(x, h, routes, active, &gate_up, || weights.iter().map(|w| w[2].clone()).collect(), mode);
        }
        let groups = active.chunks(LOADED_AT_ONCE).zip(weights.chunks(LOADED_AT_ONCE));
        groups
            .flat_map(|(active, weights)| {
                // The down projections are read while the others are computed with.
                let order: Vec<&Arc<W>> = weights.iter().flat_map(|w| [w[0], w[1]]).chain(weights.iter().map(|w| w[2])).collect();
                let mut pending = W::load(&order);
                let down = pending.split_off(2 * weights.len());
                let gate_up: Vec<Arc<W>> = pending.into_iter().map(|wait| wait()).collect();
                let weights: Vec<[&Arc<W>; 2]> = gate_up.chunks(2).map(|w| [&w[0], &w[1]]).collect();
                self.outputs_with(x, h, routes, active, &weights, || down.into_iter().map(|wait| wait()).collect(), mode)
            })
            .collect()
    }

    /// [`Self::outputs_of`] with the gate and up weights `gate_up`, and the
    /// down weights that `down` returns once the products with those are done.
    #[allow(clippy::too_many_arguments)]
    fn outputs_with<W: ExpertWeight>(
        &self,
        x: &[f32],
        h: usize,
        routes: &[Assignment],
        active: &[usize],
        gate_up: &[[&Arc<W>; 2]],
        down: impl FnOnce() -> Vec<Arc<W>>,
        mode: ActQuant,
    ) -> Vec<(usize, Vec<f32>)> {
        let inputs: Vec<QuantizedRows> =
            active.iter().map(|&e| QuantizedRows::quantize_with(&Self::gather(x, h, &routes[e].rows), h, mode)).collect();
        let gate_up: Vec<(&QuantizedRows, &Arc<W>)> = inputs.iter().zip(gate_up).flat_map(|(q, w)| [(q, w[0]), (q, w[1])]).collect();
        let projected = W::products(&gate_up);
        let hidden: Vec<QuantizedRows> = projected
            .chunks(2)
            .zip(active)
            .map(|(gu, &e)| {
                let clamp = self.experts[e].clamp();
                let kind = self.experts[e].activation();
                let act: Vec<f32> = gu[0].iter().zip(&gu[1]).map(|(&g, &u)| Mlp::activate_as(kind, clamp, g, u)).collect();
                QuantizedRows::quantize_with(&act, act.len() / routes[e].rows.len(), mode)
            })
            .collect();
        let down = down();
        let down: Vec<(&QuantizedRows, &Arc<W>)> = hidden.iter().zip(&down).collect();
        active.iter().copied().zip(W::products(&down)).collect()
    }
}

impl Module for MoeMlp {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        let mut children = vec![(ROUTER.to_string(), self.router.as_ref() as &dyn Module)];
        children.extend(self.experts.iter().enumerate().map(|(e, m)| (join_path(EXPERTS, &e.to_string()), m as &dyn Module)));
        if let Some(shared) = &self.shared {
            children.push((SHARED_EXPERTS.to_string(), shared as &dyn Module));
        }
        children
    }

    fn own_params(&self) -> Vec<crate::nn::Param> {
        match &self.bias {
            Some(bias) => vec![crate::nn::Param::dense(&join_path(ROUTER, CORRECTION_BIAS), bias)],
            None => Vec::new(),
        }
    }
}

impl Forward for MoeMlp {
    /// Inference only: routing is not differentiable here.
    fn forward(&self, x: &Tensor) -> Tensor {
        assert!(!will_record([x]), "mixture-of-experts layers support inference only");
        let h = x.size(-1);
        let xd = x.to_vec();
        let routes = self.route(x);
        let outputs = self.grouped_outputs(&xd, h, &routes).unwrap_or_else(|| {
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
        if let Some(shared) = &self.shared {
            let y = shared.forward(&Tensor::from_vec(xd.clone(), [xd.len() / h, h])).to_vec();
            out.iter_mut().zip(&y).for_each(|(o, &v)| *o += v);
        }
        Tensor::from_vec(out, x.shape().clone())
    }
}

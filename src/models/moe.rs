//! Mixture-of-experts feed-forward layer (Qwen3-MoE, Maple, DeepSeek/GLM-style).
//!
//! A dense router scores every expert per token; the `k` best experts (softmax
//! probabilities, optionally renormalised over the chosen ones) are evaluated
//! and their outputs mixed. With packed ternary experts the gate/up
//! projections of all chosen experts run in one parallel kernel pass and the
//! down projections in a second, so a decoded token costs two thread-pool
//! round trips per layer however many experts it activates (with the `gpu`
//! feature, experts large enough for the GPU take one submission per pass).

use std::collections::VecDeque;
use std::sync::Arc;

use rayon::prelude::*;

use super::config::MoeConfig;
use super::transformer::{LayerFactory, Mlp};
use crate::kernels::softmax::softmax_inplace;
use crate::kernels::ternary::{matmul_i8_routed, QuantizedRows};
use crate::kernels::{codebook, pool};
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
/// Gate of its output (Qwen4 `mlp.shared_expert_gate`).
pub const SHARED_GATE: &str = "shared_expert_gate";

/// Experts of a model that does not fit in memory loaded and computed with at
/// a time: all of those of a long prompt would take gigabytes.
const LOADED_AT_ONCE: usize = 32;

/// The part of the experts per token to read before the input is known: the
/// reads of those less certain to be chosen cost more time than they save.
const FORESEEN: (usize, usize) = (3, 4);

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
    /// Logit of the weight of the shared expert's output; absent: 1.
    shared_gate: Option<Box<dyn Projection>>,
    top_k: usize,
    normalize: bool,
    routing: super::config::Routing,
    scaling: f32,
}

/// Expert weights whose products run in one parallel pass on int8 activations.
trait ExpertWeight: Send + Sync {
    fn products(pairs: &[(&QuantizedRows, &Arc<Self>)]) -> Vec<Vec<f32>>;

    fn bytes(&self) -> &ByteStorage;

    /// Start to load `weights` of a model that does not fit in memory, so
    /// that most chosen experts are on the disk, the first ones first.
    fn load<'a>(weights: &[&'a Arc<Self>]) -> Vec<Load<'a>>;

    /// The weights `this` with their bytes in `loaded`.
    fn over(this: &Arc<Self>, loaded: ByteStorage) -> Arc<Self>;
}

impl ExpertWeight for PackedTernary {
    fn products(pairs: &[(&QuantizedRows, &Arc<Self>)]) -> Vec<Vec<f32>> {
        matmul_i8_routed(pairs)
    }

    fn bytes(&self) -> &ByteStorage {
        self.storage()
    }

    fn load<'a>(weights: &[&'a Arc<Self>]) -> Vec<Load<'a>> {
        weights.par_iter().for_each(|w| w.read_ahead());
        weights.iter().map(|w| Load::in_place(w.storage())).collect()
    }

    /// The matrix itself: the GPU knows it by its identity.
    fn over(this: &Arc<Self>, _: ByteStorage) -> Arc<Self> {
        this.clone()
    }
}

impl ExpertWeight for CodebookMatrix {
    fn products(pairs: &[(&QuantizedRows, &Arc<Self>)]) -> Vec<Vec<f32>> {
        codebook::matmul_grouped(pairs)
    }

    fn bytes(&self) -> &ByteStorage {
        self.storage()
    }

    fn load<'a>(weights: &[&'a Arc<Self>]) -> Vec<Load<'a>> {
        ByteStorage::load(&weights.iter().map(|w| w.storage()).collect::<Vec<_>>())
    }

    fn over(this: &Arc<Self>, loaded: ByteStorage) -> Arc<Self> {
        Arc::new(CodebookMatrix::over(this, loaded))
    }
}

/// Weights that one pass over the inputs of an expert takes, perhaps still on
/// their way into memory.
struct Arriving<'a, W: ExpertWeight> {
    weights: Vec<(&'a Arc<W>, Load<'a>)>,
}

impl<W: ExpertWeight> Arriving<'_, W> {
    fn is_done(&self) -> bool {
        self.weights.iter().all(|(_, load)| load.is_done())
    }

    fn wait(self) -> Vec<Arc<W>> {
        self.weights.into_iter().map(|(weight, load)| W::over(weight, load.wait())).collect()
    }
}

/// An expert being computed: its next pass takes `input` and the first of
/// the weights in `passes`, whose outputs make the input of the one after.
struct Run<'a, W: ExpertWeight> {
    expert: usize,
    input: Arc<QuantizedRows>,
    passes: VecDeque<Arriving<'a, W>>,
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
        let shared_gate =
            cfg.shared_gate.then(|| f.projection(&join_path(path, SHARED_GATE), h, 1, ProjectionKind::Dense, 0.02)).transpose()?;
        Ok(Self {
            router,
            bias,
            experts,
            shared,
            shared_gate,
            top_k: cfg.experts_per_token,
            normalize: cfg.normalize_weights,
            routing: cfg.routing,
            scaling: cfg.routed_scaling_factor,
            group_size: if cfg.n_group > 1 && cfg.topk_group > 0 { cfg.num_experts / cfg.n_group } else { 0 },
            topk_group: if cfg.n_group > 1 && cfg.topk_group > 0 { cfg.topk_group.min(cfg.n_group) } else { 0 },
        })
    }

    /// Route every token to its `top_k` best experts: softmax probabilities, or sigmoid scores ranked
    /// with the correction bias but weighted without it (DeepSeek/GLM).
    fn route(&self, x: &Tensor, top_k: usize) -> Vec<Assignment> {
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
                    self.pick(&probs, &probs, &mut order, (row, top_k), &mut routes);
                }
                Routing::Sigmoid => {
                    for p in probs.iter_mut() {
                        *p = 1.0 / (1.0 + (-*p).exp());
                    }
                    let ranked: Vec<f32> = match bias {
                        Some(b) => probs.iter().zip(b.iter()).map(|(&p, &bias)| p + bias).collect(),
                        None => probs.clone(),
                    };
                    self.pick(&probs, &ranked, &mut order, (row, top_k), &mut routes);
                }
            }
        }
        routes
    }

    /// Keep the `top_k` experts of one token: `weights` are the mixing
    /// weights, `ranked` the scores they are picked by.
    fn pick(&self, weights: &[f32], ranked: &[f32], order: &mut [usize], (row, top_k): (usize, usize), routes: &mut [Assignment]) {
        // Ties pick the lower index like `torch.topk`.
        let better = |a: &usize, b: &usize| ranked[*b].total_cmp(&ranked[*a]).then(a.cmp(b));
        if self.group_size == 0 {
            if top_k < order.len() {
                order.select_nth_unstable_by(top_k, better);
            }
            order[..top_k].sort_unstable_by(better);
            return self.assign(&order[..top_k], weights, row, routes);
        }
        order.sort_unstable_by(better);
        // Group-limited routing (DeepSeek-V3/GLM-5): only the `topk_group` best
        // groups may activate, scored by the sum of their two best experts.
        let groups = order.len() / self.group_size;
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
        self.assign(&filtered[..top_k], weights, row, routes)
    }

    fn assign(&self, chosen: &[usize], weights: &[f32], row: usize, routes: &mut [Assignment]) {
        let total: f32 = if self.normalize { chosen.iter().map(|&e| weights[e]).sum::<f32>() + 1e-20 } else { 1.0 };
        for &e in chosen {
            routes[e].rows.push(row);
            routes[e].weights.push(weights[e] / total * self.scaling);
        }
    }

    /// Expert `e`; the one after the last is the shared one.
    fn expert(&self, e: usize) -> &Mlp {
        self.experts.get(e).or(self.shared.as_ref()).expect("routes lead to experts")
    }

    /// Rows `rows` of the `[tokens, h]` buffer `x`.
    fn gather(x: &[f32], h: usize, rows: &[usize]) -> Vec<f32> {
        rows.iter().flat_map(|&r| &x[r * h..(r + 1) * h]).copied().collect()
    }

    /// Outputs of the experts `active`, `[tokens_e, h]` each, through grouped
    /// kernels; `None` unless all of them are stored alike.
    fn grouped_outputs(&self, x: (&[f32], usize), routes: &[Assignment], active: &[usize]) -> Option<Vec<(usize, Vec<f32>)>> {
        if let Some(weights) = active.iter().map(|&e| self.expert(e).codebooks()).collect::<Option<Vec<_>>>() {
            return Some(self.outputs_of(x, routes, active, &weights, codebook::ACTIVATIONS));
        }
        let packed: Vec<[(&Arc<PackedTernary>, ActQuant); 3]> = active.iter().map(|&e| self.expert(e).packed()).collect::<Option<_>>()?;
        let mode = packed.first()?[0].1;
        if packed.iter().any(|p| p[0].1 != mode) {
            return None;
        }
        let weights: Vec<_> = packed.iter().map(|p| p.map(|(w, _)| w)).collect();
        Some(self.outputs_of(x, routes, active, &weights, mode))
    }

    /// The gate, up and down weights of experts in the order they are used:
    /// the down projections are read while the others are computed with.
    fn by_use<'a, W>(weights: &[[&'a Arc<W>; 3]]) -> Vec<&'a Arc<W>> {
        weights.iter().flat_map(|w| [w[0], w[1]]).chain(weights.iter().map(|w| w[2])).collect()
    }

    /// Start to read the experts that the next input, of a few `tokens`, will
    /// choose if it is much like `input()`, for a model that does not fit in
    /// memory and often reads them. A layer's attention changes the hidden states little, and
    /// takes long enough for most of these reads.
    pub(super) fn foresee(&self, tokens: usize, input: impl FnOnce() -> Tensor) {
        let read = || self.expert(0).codebooks().is_some_and(|w| w[0].storage().is_worth_foreseeing());
        if tokens * self.top_k > LOADED_AT_ONCE || !read() {
            return;
        }
        let routes = self.route(&input(), self.top_k * FORESEEN.0 / FORESEEN.1);
        let chosen = routes.iter().zip(&self.experts).filter(|(route, _)| !route.rows.is_empty());
        let weights: Vec<_> = chosen.filter_map(|(_, expert)| expert.codebooks()).collect();
        ByteStorage::foresee(&Self::by_use(&weights).iter().map(|w| w.storage()).collect::<Vec<_>>());
    }

    /// Outputs of the experts `active` with the given gate, up and down
    /// weights, on activations quantised as `mode`. Those of a model that
    /// does not fit in memory are loaded for it, a limited number at a time.
    fn outputs_of<W: ExpertWeight>(
        &self,
        (x, h): (&[f32], usize),
        routes: &[Assignment],
        active: &[usize],
        weights: &[[&Arc<W>; 3]],
        mode: ActQuant,
    ) -> Vec<(usize, Vec<f32>)> {
        let load = weights.first().is_some_and(|w| w[0].bytes().outgrows_memory());
        let at_once = if load { LOADED_AT_ONCE } else { weights.len().max(1) };
        let groups = active.chunks(at_once).zip(weights.chunks(at_once));
        groups
            .flat_map(|(active, weights)| {
                let order = Self::by_use(weights);
                let loads = if load { W::load(&order) } else { order.iter().map(|w| Load::in_place(w.bytes())).collect() };
                let mut arriving = order.into_iter().zip(loads);
                let mut take = |n: usize| Arriving { weights: arriving.by_ref().take(n).collect() };
                let gate_up: Vec<_> = active.iter().map(|_| take(2)).collect();
                // All experts of a single token take the same input.
                let mut last: Option<(&[usize], Arc<QuantizedRows>)> = None;
                let runs = gate_up.into_iter().zip(active).map(|(gate_up, &expert)| {
                    let rows = &routes[expert].rows[..];
                    let quantize = || (rows, Arc::new(QuantizedRows::quantize_with(&Self::gather(x, h, rows), h, mode)));
                    let (_, input) = last.take().filter(|(of, _)| *of == rows).unwrap_or_else(quantize);
                    last = Some((rows, input.clone()));
                    Run { expert, input, passes: [gate_up, take(1)].into() }
                });
                self.finish(runs.collect(), mode)
            })
            .collect()
    }

    /// The outputs of `runs`, each computed as soon as its weights are there.
    fn finish<W: ExpertWeight>(&self, mut runs: Vec<Run<'_, W>>, mode: ActQuant) -> Vec<(usize, Vec<f32>)> {
        let mut outputs = Vec::with_capacity(runs.len());
        while !runs.is_empty() {
            let (mut ready, mut waiting) = (Vec::new(), Vec::new());
            for run in runs {
                if run.passes[0].is_done() {
                    ready.push(run)
                } else {
                    waiting.push(run)
                }
            }
            if ready.is_empty() {
                // Weights are read in the order they were asked for.
                ready.push(waiting.remove(0));
            }
            let now: Vec<Vec<Arc<W>>> = ready.iter_mut().map(|run| run.passes.pop_front().expect("a pass is left").wait()).collect();
            let pairs: Vec<_> = ready.iter().zip(&now).flat_map(|(run, weights)| weights.iter().map(|w| (&*run.input, w))).collect();
            let mut products = W::products(&pairs).into_iter();
            // The next input of a run, computed in place of its gate product.
            let mut hidden = Vec::new();
            for (run, weights) in ready.into_iter().zip(&now) {
                let product = products.next().expect("one product per pair");
                match weights[..] {
                    [_, _] => hidden.push((run, product, products.next().expect("one product per pair"), None)),
                    _ => outputs.push((run.expert, product)),
                }
            }
            pool::for_each_chunk(&mut hidden, 1, |_, hidden| {
                let (run, gate, up, input) = &mut hidden[0];
                let mlp = self.expert(run.expert);
                gate.iter_mut().zip(up.iter()).for_each(|(g, &u)| *g = Mlp::activate_as(mlp.activation(), mlp.clamp(), *g, u));
                *input = Some(QuantizedRows::quantize_with(gate, gate.len() / run.input.tokens(), mode));
            });
            waiting.extend(hidden.into_iter().map(|(run, _, _, input)| Run { input: Arc::new(input.expect("computed above")), ..run }));
            runs = waiting;
        }
        outputs.sort_by_key(|&(expert, _)| expert);
        outputs
    }
}

impl Module for MoeMlp {
    fn children(&self) -> Vec<(String, &dyn Module)> {
        let mut children = vec![(ROUTER.to_string(), self.router.as_ref() as &dyn Module)];
        children.extend(self.experts.iter().enumerate().map(|(e, m)| (join_path(EXPERTS, &e.to_string()), m as &dyn Module)));
        if let Some(shared) = &self.shared {
            children.push((SHARED_EXPERTS.to_string(), shared as &dyn Module));
        }
        children.extend(self.shared_gate.iter().map(|gate| (SHARED_GATE.to_string(), gate.as_ref() as &dyn Module)));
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
        let mut routes = self.route(x, self.top_k);
        // The shared expert takes every token, in the same passes as the
        // others if it can.
        let tokens = xd.len() / h;
        routes.extend(self.shared.iter().map(|_| Assignment {
            rows: (0..tokens).collect(),
            weights: self.shared_gate.as_ref().map_or_else(|| vec![1.0; tokens], |gate| gate.forward(x).sigmoid().to_vec()),
        }));
        let active: Vec<usize> = (0..routes.len()).filter(|&e| !routes[e].rows.is_empty()).collect();
        let alone = |active: &[usize]| -> Vec<(usize, Vec<f32>)> {
            let output = |e: usize| {
                let rows = Self::gather(&xd, h, &routes[e].rows);
                self.expert(e).forward(&Tensor::from_vec(rows, [routes[e].rows.len(), h])).to_vec()
            };
            active.iter().map(|&e| (e, output(e))).collect()
        };
        let (routed, shared) = active.split_at(active.len() - usize::from(self.shared.is_some()));
        let grouped = |active: &[usize]| self.grouped_outputs((&xd, h), &routes, active);
        let outputs = grouped(&active)
            .or_else(|| (!shared.is_empty()).then(|| grouped(routed)).flatten().map(|y| [y, alone(shared)].concat()))
            .unwrap_or_else(|| alone(&active));
        let mut out = vec![0.0; xd.len()];
        for (e, y) in outputs {
            for ((&row, &w), yr) in routes[e].rows.iter().zip(&routes[e].weights).zip(y.chunks(h)) {
                out[row * h..(row + 1) * h].iter_mut().zip(yr).for_each(|(o, &v)| *o += w * v);
            }
        }
        Tensor::from_vec(out, x.shape().clone())
    }
}

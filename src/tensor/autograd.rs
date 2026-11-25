//! Reverse-mode automatic differentiation.
//!
//! Every differentiable operation records a [`Node`] holding its inputs and a
//! [`Backward`] implementation. [`run_backward`] walks the graph in reverse
//! topological order and accumulates gradients into leaf tensors.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};

use super::Tensor;
use crate::kernels::vector::add_assign;

/// Gradient rule of one operation.
pub trait Backward: Send + Sync {
    /// Operation name (shown by `Tensor::grad_fn_name`).
    fn name(&self) -> &'static str;

    /// Given the gradient of the output, return the gradient of every input
    /// (`None` for inputs that do not need one).
    fn backward(&self, ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>>;
}

/// Inputs of a node together with which of them require gradients.
pub struct Ctx<'a> {
    inputs: &'a [Tensor],
    needs: Vec<bool>,
}

impl<'a> Ctx<'a> {
    pub fn input(&self, i: usize) -> &Tensor {
        &self.inputs[i]
    }

    pub fn num_inputs(&self) -> usize {
        self.inputs.len()
    }

    pub fn needs(&self, i: usize) -> bool {
        self.needs[i]
    }

    /// Compute the gradient of input `i` only when it is required.
    pub fn grad_for(&self, i: usize, f: impl FnOnce() -> Vec<f32>) -> Option<Vec<f32>> {
        self.needs[i].then(f)
    }
}

/// An edge of the autograd graph.
pub(crate) struct Node {
    pub op: Box<dyn Backward>,
    pub inputs: Vec<Tensor>,
}

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// Whether new operations record autograd history on this thread.
pub fn is_grad_enabled() -> bool {
    GRAD_ENABLED.with(|g| g.get())
}

/// Enable or disable graph recording; returns the previous value.
pub fn set_grad_enabled(enabled: bool) -> bool {
    GRAD_ENABLED.with(|g| g.replace(enabled))
}

/// RAII guard that disables gradient recording until dropped.
pub struct NoGradGuard {
    prev: bool,
}

impl NoGradGuard {
    pub fn new() -> Self {
        Self { prev: set_grad_enabled(false) }
    }
}

impl Default for NoGradGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for NoGradGuard {
    fn drop(&mut self) {
        set_grad_enabled(self.prev);
    }
}

/// Run `f` without recording gradients (`with torch.no_grad():`).
pub fn no_grad<R>(f: impl FnOnce() -> R) -> R {
    let _guard = NoGradGuard::new();
    f()
}

/// Reverse topological order of the graph reachable from `root`.
fn topo_order(root: &Tensor) -> Vec<Tensor> {
    let mut order = Vec::new();
    let mut visited = HashSet::new();
    let mut stack = vec![(root.clone(), false)];
    while let Some((t, expanded)) = stack.pop() {
        if expanded {
            order.push(t);
            continue;
        }
        if !visited.insert(t.id()) {
            continue;
        }
        stack.push((t.clone(), true));
        if let Some(node) = t.node() {
            for inp in node.inputs.iter().filter(|i| i.requires_grad() && !visited.contains(&i.id())) {
                stack.push((inp.clone(), false));
            }
        }
    }
    order.reverse();
    order
}

/// Add `grad` into an optional accumulator, taking ownership when it is empty.
pub(crate) fn accumulate_into(slot: &mut Option<Vec<f32>>, grad: Vec<f32>) {
    match slot {
        Some(acc) => add_assign(acc, &grad),
        None => *slot = Some(grad),
    }
}

/// Whether an operation on `inputs` is recorded in the autograd graph.
pub fn will_record<'a>(inputs: impl IntoIterator<Item = &'a Tensor>) -> bool {
    is_grad_enabled() && inputs.into_iter().any(Tensor::requires_grad)
}

/// Gradient rule of operations whose output gradient passes through
/// unchanged (reshapes, straight-through estimators).
pub(crate) struct PassThrough(pub &'static str);

impl Backward for PassThrough {
    fn name(&self) -> &'static str {
        self.0
    }

    fn backward(&self, _ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        vec![Some(grad.to_vec())]
    }
}

/// Back-propagate `seed` (the gradient of `root`) through the graph.
pub(crate) fn run_backward(root: &Tensor, seed: Vec<f32>) {
    let _guard = NoGradGuard::new();
    let mut grads: HashMap<usize, Option<Vec<f32>>> = HashMap::new();
    grads.insert(root.id(), Some(seed));

    for t in topo_order(root) {
        let Some(grad) = grads.remove(&t.id()).flatten() else { continue };
        let Some(node) = t.node() else {
            t.accumulate_grad(grad);
            continue;
        };
        let ctx = Ctx { inputs: &node.inputs, needs: node.inputs.iter().map(Tensor::requires_grad).collect() };
        let input_grads = node.op.backward(&ctx, &grad);
        debug_assert_eq!(input_grads.len(), node.inputs.len(), "{} returned wrong arity", node.op.name());
        for (inp, g) in node.inputs.iter().zip(input_grads) {
            if let Some(g) = g.filter(|_| inp.requires_grad()) {
                debug_assert_eq!(g.len(), inp.numel(), "{} gradient size mismatch", node.op.name());
                accumulate_into(grads.entry(inp.id()).or_default(), g);
            }
        }
    }
}

/// Numerically verify the analytic gradients of `f` at `inputs` with central
/// differences (`torch.autograd.gradcheck`). `f` must return a scalar.
pub fn gradcheck(f: impl Fn(&[Tensor]) -> Tensor, inputs: &[Tensor], eps: f32, tolerance: f32) -> std::result::Result<(), String> {
    for t in inputs {
        t.zero_grad();
    }
    let out = f(inputs);
    if out.numel() != 1 {
        return Err(format!("gradcheck needs a scalar output, got shape {}", out.shape()));
    }
    out.backward();

    for (ti, t) in inputs.iter().enumerate().filter(|(_, t)| t.requires_grad()) {
        let analytic = t.grad().map(|g| g.to_vec()).unwrap_or_else(|| vec![0.0; t.numel()]);
        for (i, &expected) in analytic.iter().enumerate() {
            let orig = t.data()[i];
            let eval = |v: f32| {
                t.data_mut()[i] = v;
                let y = no_grad(|| f(inputs).item());
                t.data_mut()[i] = orig;
                y
            };
            let numeric = (eval(orig + eps) - eval(orig - eps)) / (2.0 * eps);
            let err = (numeric - expected).abs();
            let scale = 1.0f32.max(numeric.abs()).max(expected.abs());
            if err / scale > tolerance {
                return Err(format!("input {ti} element {i}: analytic {expected:.6} vs numeric {numeric:.6}"));
            }
        }
    }
    Ok(())
}

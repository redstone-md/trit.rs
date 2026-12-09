//! Fused scaled dot-product attention.

use crate::kernels::attention::{self, AttentionShape};
use crate::tensor::{will_record, Backward, Ctx, Tensor};

struct AttentionBackward {
    shape: AttentionShape,
    probs: Vec<f32>,
}

impl Backward for AttentionBackward {
    fn name(&self) -> &'static str {
        "ScaledDotProductAttentionBackward"
    }

    fn backward(&self, ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let (q, k, v) = (ctx.input(0).data(), ctx.input(1).data(), ctx.input(2).data());
        let (dq, dk, dv) = attention::backward(&self.shape, &q, &k, &v, &self.probs, grad);
        vec![Some(dq), Some(dk), Some(dv)]
    }
}

/// Grouped-query attention. `q: [B, Tq, Hq, D]`, `k, v: [B, Tk, Hkv, D]`.
pub fn scaled_dot_product_attention(q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> Tensor {
    windowed_attention(q, k, v, causal, None)
}

/// [`scaled_dot_product_attention`] where each query also sees at most the
/// `window` keys before it (sliding-window attention).
pub fn windowed_attention(q: &Tensor, k: &Tensor, v: &Tensor, causal: bool, window: Option<usize>) -> Tensor {
    windowed_attention_scaled(q, k, v, causal, window, None)
}

/// [`windowed_attention`] with a score scale override (`None`: `1/√head_dim`).
pub fn windowed_attention_scaled(q: &Tensor, k: &Tensor, v: &Tensor, causal: bool, window: Option<usize>, scale: Option<f32>) -> Tensor {
    assert!(q.ndim() == 4 && k.ndim() == 4 && v.ndim() == 4, "attention expects rank-4 tensors");
    assert_eq!(k.shape(), v.shape(), "keys and values must have the same shape");
    let (b, tq, hq, d) = (q.size(0), q.size(1), q.size(2), q.size(3));
    let (tk, hkv) = (k.size(1), k.size(2));
    let mut shape = AttentionShape::contiguous(b, tq, tk, hq, hkv, d, causal).with_window(window);
    if let Some(scale) = scale {
        shape.scale = scale;
    }
    let mut out = vec![0.0; q.numel()];
    // Attention weights are only kept when the result is part of a graph.
    let track = will_record([q, k, v]);
    let mut probs = if track { vec![0.0; shape.probs_numel()] } else { Vec::new() };
    attention::forward(&shape, &q.data(), &k.data()[..], &v.data()[..], &mut out, track.then_some(probs.as_mut_slice()));
    Tensor::from_op(out, q.shape().clone(), AttentionBackward { shape, probs }, vec![q.clone(), k.clone(), v.clone()])
}

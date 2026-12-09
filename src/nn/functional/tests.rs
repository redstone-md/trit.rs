//! Gradient and equivalence checks of the fused operations.

use std::sync::Arc;

use super::*;
use crate::quant::{ActQuant, PackedTernary};
use crate::tensor::gradcheck;
use crate::testing::param as p;

#[test]
fn linear_grads() {
    let (x, w, b) = (p(&[2, 3, 4], 1), p(&[5, 4], 2), p(&[5], 3));
    gradcheck(|t| linear(&t[0], &t[1], Some(&t[2])).square().sum(), &[x, w, b], 1e-2, 2e-2).unwrap();
}

#[test]
fn rms_norm_grads() {
    let (x, w) = (p(&[3, 6], 4), p(&[6], 5));
    gradcheck(|t| rms_norm(&t[0], &t[1], 1e-5).mul(&t[0]).sum(), &[x, w], 1e-2, 2e-2).unwrap();
}

#[test]
fn rope_is_orthogonal_and_differentiable() {
    let tables = Arc::new(RopeTables::new(4, 16, 10000.0));
    let x = p(&[1, 3, 2, 4], 6);
    let y = rope(&x, &tables, 2);
    let n = |t: &Tensor| t.square().sum().item();
    assert!((n(&x) - n(&y)).abs() < 1e-4);
    let w = Tensor::randn([1, 3, 2, 4]);
    gradcheck(|t| rope(&t[0], &tables, 1).mul(&w).sum(), &[x], 1e-2, 1e-2).unwrap();
}

#[test]
fn attention_grads_gqa_causal() {
    let (q, k, v) = (p(&[2, 3, 4, 2], 7), p(&[2, 3, 2, 2], 8), p(&[2, 3, 2, 2], 9));
    let w = Tensor::randn([2, 3, 4, 2]);
    gradcheck(|t| scaled_dot_product_attention(&t[0], &t[1], &t[2], true).mul(&w).sum(), &[q, k, v], 1e-2, 2e-2).unwrap();
}

#[test]
fn attention_matches_composite_ops() {
    let (q, k, v) = (p(&[1, 4, 2, 3], 10), p(&[1, 4, 2, 3], 11), p(&[1, 4, 2, 3], 12));
    let fused = scaled_dot_product_attention(&q, &k, &v, false);
    let qt = q.permute(&[0, 2, 1, 3]);
    let kt = k.permute(&[0, 2, 3, 1]);
    let vt = v.permute(&[0, 2, 1, 3]);
    let scores = qt.matmul(&kt).mul_scalar(1.0 / 3f32.sqrt()).softmax(-1);
    let reference = scores.matmul(&vt).permute(&[0, 2, 1, 3]);
    assert!(fused.allclose(&reference, 1e-4, 1e-5));
}

#[test]
fn cross_entropy_value_and_grads() {
    let logits = Tensor::from_vec(vec![1.0, 2.0, 3.0], [1, 3]);
    assert!((cross_entropy(&logits, &[2], None).item() - 0.4076).abs() < 1e-3);
    let x = p(&[4, 5], 13);
    gradcheck(|t| cross_entropy(&t[0], &[1, 0, 4, 2], Some(0)), &[x], 1e-2, 1e-2).unwrap();
}

#[test]
fn embedding_grads() {
    let w = p(&[6, 3], 14);
    let m = Tensor::randn([2, 2, 3]);
    gradcheck(|t| embedding(&t[0], &[1, 5, 1, 0], &[2, 2]).mul(&m).sum(), &[w], 1e-2, 1e-2).unwrap();
}

#[test]
fn ste_ops_pass_gradients_through() {
    let w = p(&[4, 4], 15);
    let q = ternary_ste(&w);
    let scale = crate::quant::absmean_scale(&w.data());
    assert!(q.data().iter().all(|v| (v.abs() - scale).abs() < 1e-6 || *v == 0.0));
    q.sum().backward();
    assert!(w.grad().unwrap().data().iter().all(|&g| g == 1.0));
    let x = p(&[2, 8], 16);
    activation_quant(&x).sum().backward();
    assert!(x.grad().unwrap().data().iter().all(|&g| g == 1.0));
}

#[test]
fn packed_linear_matches_ste_linear() {
    let w = p(&[7, 10], 17);
    let x = p(&[3, 10], 18);
    let packed = Arc::new(PackedTernary::quantize(&w.data(), 7, 10, crate::quant::TernaryLayout::COMPUTE).unwrap());
    for aq in [false, true] {
        let xin = if aq { activation_quant(&x) } else { x.clone() };
        let want = linear(&xin, &ternary_ste(&w), None);
        let got = packed_linear(&x, &packed, aq);
        assert!(got.allclose(&want, 1e-4, 1e-4), "act quant {aq}");
    }
    let fused = packed_linear_many(&x, &[&packed, &packed], ActQuant::Token);
    assert!(fused.iter().all(|y| y.allclose(&packed_linear(&x, &packed, true), 0.0, 0.0)));
    x.zero_grad();
    packed_linear(&x, &packed, true).sum().backward();
    let dense = Tensor::from_vec(packed.to_f32(), [7, 10]);
    let want = Tensor::ones([3, 7]).matmul(&dense);
    assert!(x.grad().unwrap().allclose(&want, 1e-5, 1e-5));
}

#[test]
fn dropout_respects_mode() {
    let x = Tensor::ones([1000]).requires_grad_();
    assert_eq!(dropout(&x, 0.5, false).to_vec(), x.to_vec());
    let y = dropout(&x, 0.5, true);
    let kept = y.data().iter().filter(|&&v| v > 0.0).count();
    assert!(kept > 400 && kept < 600);
}

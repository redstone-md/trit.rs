//! Gradient checks of the tensor operations.

use crate::tensor::{gradcheck, Tensor};
use crate::testing::param;

#[test]
fn broadcasting_add_mul_grad() {
    let a = param(&[2, 3], 1);
    let b = param(&[3], 2);
    gradcheck(|x| x[0].mul(&x[1]).add(&x[1]).sum(), &[a, b], 1e-2, 1e-2).unwrap();
}

#[test]
fn general_broadcast_div_grad() {
    let a = param(&[2, 3], 3);
    let b = Tensor::uniform([2, 1], 1.0, 2.0).requires_grad_();
    gradcheck(|x| x[0].div(&x[1]).sum(), &[a, b], 1e-2, 1e-2).unwrap();
}

#[test]
fn unary_grads() {
    let x = Tensor::uniform([7], 0.5, 2.0).requires_grad_();
    gradcheck(
        |x| {
            let v = &x[0];
            v.exp().add(&v.log()).add(&v.sqrt()).add(&v.tanh()).add(&v.silu()).add(&v.gelu()).add(&v.sigmoid()).add(&v.powf(1.5)).sum()
        },
        &[x],
        1e-3,
        2e-2,
    )
    .unwrap();
}

#[test]
fn reductions_and_layout_grads() {
    let x = param(&[2, 3, 4], 4);
    gradcheck(|x| x[0].sum_dim(1, false).square().sum(), std::slice::from_ref(&x), 1e-2, 1e-2).unwrap();
    gradcheck(|x| x[0].permute(&[2, 0, 1]).narrow(0, 1, 2).square().sum(), std::slice::from_ref(&x), 1e-2, 1e-2).unwrap();
    gradcheck(|x| x[0].max_dim(-1, false).sum(), std::slice::from_ref(&x), 1e-3, 1e-2).unwrap();
    gradcheck(|x| Tensor::cat(&[x[0].clone(), x[0].square()], 1).sum(), &[x], 1e-2, 1e-2).unwrap();
}

#[test]
fn softmax_grads_any_dim() {
    let x = param(&[2, 3, 4], 5);
    let w = Tensor::randn([2, 3, 4]);
    gradcheck(|x| x[0].softmax(1).mul(&w).sum(), std::slice::from_ref(&x), 1e-2, 1e-2).unwrap();
    gradcheck(|x| x[0].log_softmax(-1).mul(&w).sum(), &[x], 1e-2, 1e-2).unwrap();
}

#[test]
fn matmul_values_and_grads() {
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]);
    let b = Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0], [3, 2]);
    assert_eq!(a.matmul(&b).to_vec(), vec![4.0, 5.0, 10.0, 11.0]);
    let a = param(&[2, 3, 4], 6);
    let b = param(&[4, 5], 7);
    let c = param(&[2, 4, 5], 8);
    gradcheck(|x| x[0].matmul(&x[1]).square().sum(), &[a.clone(), b], 1e-2, 2e-2).unwrap();
    gradcheck(|x| x[0].matmul(&x[1]).square().sum(), &[a, c], 1e-2, 2e-2).unwrap();
}

#[test]
fn empty_batched_matmul() {
    let a = Tensor::zeros([2, 0, 3]).requires_grad_();
    let b = Tensor::zeros([2, 3, 4]).requires_grad_();
    let c = a.matmul(&b);
    assert_eq!(c.dims(), &[2, 0, 4]);
    c.sum().backward();
    assert_eq!(b.grad().unwrap().to_vec(), vec![0.0; 24]);
}

#[test]
fn reshape_shares_storage_and_argmax() {
    let x = Tensor::from_vec(vec![1.0, 5.0, 3.0, 9.0, 2.0, 4.0], [2, 3]);
    assert_eq!(x.argmax(-1), vec![1, 0]);
    assert_eq!(x.argmax(0), vec![1, 0, 1]);
    let y = x.reshape([3, 2]);
    x.data_mut()[0] = 7.0;
    assert_eq!(y.data()[0], 7.0);
    assert_eq!(x.t().dims(), &[3, 2]);
    assert_eq!(x.t().to_vec(), vec![7.0, 9.0, 5.0, 2.0, 3.0, 4.0]);
}

#[test]
fn no_grad_disables_graph() {
    let x = param(&[3], 9);
    let y = crate::tensor::no_grad(|| x.square());
    assert!(!y.requires_grad());
    let z = x.square();
    assert_eq!(z.grad_fn_name(), Some("UnaryBackward"));
}

#[test]
fn permute_rejects_axes_that_are_not_a_permutation() {
    use crate::testing::panic_message;
    let t = Tensor::from_vec((0..6).map(|v| v as f32).collect(), [3, 2]);
    let cases: [(&[usize], &str); 4] =
        [(&[1, 1], "axis 1 repeated"), (&[0, 0], "axis 0 repeated"), (&[0, 5], "axis 5 out of range"), (&[1], "does not order")];
    for (perm, why) in cases {
        let got = panic_message(|| t.permute(perm).shape().clone());
        assert!(got.as_deref().is_some_and(|m| m.contains(why)), "permute({perm:?}) of [3, 2]: {got:?}");
    }
    assert_eq!(t.permute(&[1, 0]).to_vec(), [0.0, 2.0, 4.0, 1.0, 3.0, 5.0]);
}

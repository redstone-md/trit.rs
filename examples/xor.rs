//! PyTorch-style training of a small ternary MLP on XOR.
//!
//! `cargo run --release --example xor`

use trit::prelude::*;

fn main() {
    manual_seed(0);
    let x = Tensor::from_vec(vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], [4, 2]);
    let y = Tensor::from_vec(vec![0.0, 1.0, 1.0, 0.0], [4, 1]);

    // Hidden layer with ternary weights, full-precision read-out.
    let net = Sequential::new()
        .push(BitLinear::new(2, 16, false))
        .push(Activation::Gelu)
        .push(Linear::new(16, 1, true))
        .push(Activation::Sigmoid);
    let mut opt = AdamW::from_params(net.named_parameters(), AdamWConfig { lr: 0.05, weight_decay: 0.0, ..Default::default() });

    for epoch in 0..=500 {
        opt.zero_grad();
        let loss = F::binary_cross_entropy(&net.forward(&x), &y);
        loss.backward();
        opt.step();
        if epoch % 100 == 0 {
            println!("epoch {epoch:>3}  loss {:.4}", loss.item());
        }
    }

    let pred = no_grad(|| net.forward(&x));
    for (i, p) in pred.to_vec().iter().enumerate() {
        println!("{:?} -> {p:.3}", &x.to_vec()[i * 2..i * 2 + 2]);
    }
}

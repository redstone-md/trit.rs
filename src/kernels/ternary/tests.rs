use super::backward::{matmul_transposed_rows, matmul_transposed_tiled, matmul_transposed_with};
use super::int8::{matmul_i8_grouped_with, matmul_i8_with};
use super::quantized::blockwise;
use super::*;
use crate::dtype::Half;
use crate::kernels::gemm::transpose;
use crate::kernels::planar2;
use crate::quant::{ActQuant, PLANAR_BLOCK, PLANAR_BLOCK_BYTES};
use crate::testing::{assert_close, naive_matmul, randn_vec};

/// `x · Wᵀ` with the dequantised weights.
fn reference(x: &[f32], tokens: usize, w: &PackedTernary) -> Vec<f32> {
    let (out, inp) = w.shape();
    naive_matmul(x, &transpose(&w.to_f32(), out, inp), tokens, inp, out)
}

fn random_matrix(rows: usize, cols: usize, seed: u64) -> PackedTernary {
    PackedTernary::quantize(&randn_vec(rows * cols, seed), rows, cols, TernaryLayout::Planar2).unwrap()
}

#[test]
fn grouped_kernel_handles_different_token_counts() {
    let ws = [random_matrix(40, 300, 61), random_matrix(7, 300, 62)];
    let xs =
        [QuantizedRows::quantize(&randn_vec(300, 63), 300), QuantizedRows::quantize_with(&randn_vec(3 * 300, 64), 300, ActQuant::Block)];
    let got = matmul_i8_grouped(&[(&xs[0], &ws[0]), (&xs[1], &ws[1]), (&xs[1], &ws[0])]);
    for ((x, w), y) in [(&xs[0], &ws[0]), (&xs[1], &ws[1]), (&xs[1], &ws[0])].into_iter().zip(&got) {
        let mut want = vec![0.0; x.tokens() * w.rows()];
        matmul_i8(x, w, &mut want);
        assert_eq!(y, &want);
    }
}

/// Products written into recycled buffers (NaN in tests) are those written
/// into new ones, for a group of matrices and for a single one.
#[test]
fn products_overwrite_recycled_outputs() {
    use crate::kernels::buffers;
    use std::sync::Arc;
    let ws = [random_matrix(40, 300, 71), random_matrix(24, 300, 72)];
    for tokens in [1, 5] {
        let x = QuantizedRows::quantize(&randn_vec(tokens * 300, 73), 300);
        for layout in [TernaryLayout::Planar2, TernaryLayout::OneHot3] {
            let ws: Vec<Arc<PackedTernary>> = ws.iter().map(|w| Arc::new(w.to_layout(layout))).collect();
            let products = || [matmul_i8_routed(&[(&x, &ws[0]), (&x, &ws[1])]), matmul_i8_routed(&[(&x, &ws[1])])];
            let fresh = buffers::unrecycled(products);
            let _scope = buffers::Recycling::enter();
            for w in ws.iter().chain(&ws) {
                buffers::recycle(vec![0.0; tokens * w.rows()]);
            }
            assert_eq!(products(), fresh, "{layout:?}, {tokens} tokens");
        }
    }
}

#[test]
fn fused_kernel_matches_separate_kernels() {
    let ws = [random_matrix(5, 300, 31), random_matrix(9, 300, 32), random_matrix(2, 300, 33)];
    for tokens in [1, 3] {
        let x = QuantizedRows::quantize(&randn_vec(tokens * 300, 34), 300);
        for layout in [TernaryLayout::Planar2, TernaryLayout::OneHot3] {
            let ws: Vec<PackedTernary> = ws.iter().map(|w| w.to_layout(layout)).collect();
            let fused = matmul_i8_many(&x, &ws.iter().collect::<Vec<_>>());
            for (w, got) in ws.iter().zip(&fused) {
                let mut want = vec![0.0; tokens * w.rows()];
                matmul_i8(&x, w, &mut want);
                assert_eq!(got, &want, "{layout:?}, {tokens} tokens");
            }
        }
    }
}

#[test]
fn planar_dot_matches_decoded_dot() {
    for cols in [1, 100, 128, 300] {
        let w = random_matrix(3, cols, 21);
        let x = QuantizedRows::quantize(&randn_vec(cols, 22), cols);
        let mut row = vec![0i8; cols];
        for j in 0..3 {
            w.decode_row(j, &mut row);
            let want = dot_i8_scalar(x.row(0), &row);
            for isa in Isa::available() {
                let mut sum = [0];
                planar2::sums(isa, w.row(j), &[x.padded_row(0)], &mut sum);
                assert_eq!(sum[0] - x.sums[0], want, "{isa:?}, cols {cols}");
            }
        }
    }
}

#[test]
fn simd_dot_matches_scalar() {
    crate::rng::manual_seed(11);
    for n in [1, 31, 32, 33, 100, 257] {
        let x: Vec<i8> = (0..n).map(|i| ((i * 37 % 255) - 127) as i8).collect();
        let w: Vec<i8> = (0..n).map(|i| (i % 3) as i8 - 1).collect();
        assert_eq!(dot_i8(&x, &w), dot_i8_scalar(&x, &w), "n = {n}");
    }
}

#[test]
fn f32_kernel_matches_reference() {
    for &(tokens, out, inp) in &[(1, 5, 7), (1, 9, 300), (3, 17, 33), (9, 64, 128)] {
        for layout in [TernaryLayout::Planar2, TernaryLayout::OneHot3] {
            let w = random_matrix(out, inp, 5).to_layout(layout);
            let x = randn_vec(tokens * inp, 6);
            let mut y = vec![0.0; tokens * out];
            matmul_f32(&x, tokens, &w, &mut y);
            assert_close(&y, &reference(&x, tokens, &w), 1e-4);
        }
    }
}

#[test]
fn kernels_give_every_token_the_outputs_of_a_single_token_pass() {
    let (out, inp, tokens) = (24, 300, 5);
    let w: Vec<f32> = (0..out * inp).map(|i| [0.5, 0.0, -0.5][(i * 7 + i / 13) % 3] * (1 + (i % inp) / 128) as f32).collect();
    let blocked = PackedTernary::from_ternary_groups(&w, out, inp, TernaryLayout::Planar2).unwrap().unwrap();
    let x = randn_vec(tokens * inp, 71);
    for w in [random_matrix(out, inp, 72), random_matrix(out, inp, 72).to_layout(TernaryLayout::OneHot3), blocked] {
        let mut all = vec![0.0; tokens * out];
        matmul_f32(&x, tokens, &w, &mut all);
        let q = QuantizedRows::quantize_with(&x, inp, ActQuant::Block);
        let mut all_i8 = vec![0.0; tokens * out];
        matmul_i8(&q, &w, &mut all_i8);
        for t in 0..tokens {
            let row = &x[t * inp..(t + 1) * inp];
            let mut one = vec![0.0; out];
            matmul_f32(row, 1, &w, &mut one);
            assert_eq!(&all[t * out..(t + 1) * out], &one[..], "{:?}, token {t}", w.layout());
            matmul_i8(&QuantizedRows::quantize_with(row, inp, ActQuant::Block), &w, &mut one);
            assert_eq!(&all_i8[t * out..(t + 1) * out], &one[..], "{:?}, token {t}", w.layout());
        }
    }
}

#[test]
fn block_scaled_weights_and_activations_match_reference() {
    use crate::quant::fake_quantize_row_i8;
    let (out, inp) = (11, 300);
    // Group-ternary weights with a different magnitude per 128-column block.
    let w: Vec<f32> = (0..out * inp).map(|i| [0.5, 0.0, -0.5][(i * 7 + i / 13) % 3] * (1 + (i % inp) / 128) as f32).collect();
    let packed = PackedTernary::from_ternary_groups(&w, out, inp, TernaryLayout::Planar2).unwrap().unwrap();
    assert!(packed.block_scales().is_some());
    for tokens in [1, 3] {
        let x = randn_vec(tokens * inp, 51);
        for mode in [ActQuant::Token, ActQuant::Block] {
            let group = mode.group(inp);
            let mut xq = vec![0.0; x.len()];
            for (o, row) in xq.chunks_mut(inp).zip(x.chunks(inp)) {
                o.chunks_mut(group).zip(row.chunks(group)).for_each(|(o, part)| fake_quantize_row_i8(part, o));
            }
            let want = naive_matmul(&xq, &transpose(&w, out, inp), tokens, inp, out);
            let q = QuantizedRows::quantize_with(&x, inp, mode);
            for layout in [TernaryLayout::Planar2, TernaryLayout::OneHot3] {
                let w = packed.to_layout(layout);
                let mut y = vec![0.0; tokens * out];
                matmul_i8(&q, &w, &mut y);
                assert_close(&y, &want, 1e-3);
                assert_close(&matmul_i8_many(&q, &[&w, &w])[1], &want, 1e-3);
            }
            let mut y = vec![0.0; tokens * out];
            matmul_f32(&x, tokens, &packed, &mut y);
            assert_close(&y, &naive_matmul(&x, &transpose(&w, out, inp), tokens, inp, out), 1e-3);
        }
    }
}

/// A `Planar2` matrix with random ternary weights and, optionally, random
/// `f16` block scales.
fn random_ternary(rows: usize, cols: usize, block_scales: bool, seed: u64) -> PackedTernary {
    let levels: Vec<i8> = randn_vec(rows * cols, seed).iter().map(|&v| (v * 1.5).round().clamp(-1.0, 1.0) as i8).collect();
    let w = PackedTernary::from_ternary(&levels, rows, cols, 0.75, TernaryLayout::Planar2).unwrap();
    if !block_scales {
        return w;
    }
    let scales: Vec<f32> = randn_vec(rows * w.blocks(), seed + 1).iter().map(|v| 0.25 + v.abs()).collect();
    let mut bytes = vec![0u8; scales.len() * crate::dtype::HALF_BYTES];
    Half::F16.encode_into(&scales, &mut bytes);
    w.with_block_scales(crate::storage::ByteStorage::owned(bytes)).unwrap()
}

/// `x · Wᵀ` straight from the definition: exact integer dot products of
/// every block, then the scales (`f64` in block-scaled mode).
fn int8_reference(x: &QuantizedRows, w: &PackedTernary) -> Vec<f32> {
    let mut y = vec![0.0; x.tokens() * w.rows()];
    let mut row = vec![0i8; w.cols()];
    for j in 0..w.rows() {
        w.decode_row(j, &mut row);
        for t in 0..x.tokens() {
            let dots = x.row(t).chunks(PLANAR_BLOCK).zip(row.chunks(PLANAR_BLOCK)).map(|(q, r)| dot_i8_scalar(q, r));
            y[t * w.rows() + j] = if blockwise(x, w) {
                dots.enumerate().map(|(b, d)| d as f64 * x.scale(t, b) as f64 * w.scale_of(j, b) as f64).sum::<f64>() as f32
            } else {
                dots.sum::<i32>() as f32 * x.scale(t, 0) * w.scale()
            };
        }
    }
    y
}

#[test]
fn every_isa_matches_int8_reference() {
    let mut seed = 100;
    for isa in Isa::available() {
        for &(tokens, rows, cols) in &[
            (1, 9, 128),
            (2, 5, 300),
            (3, 7, 640),
            (5, 3, 1000),
            (8, 4, 256),
            (11, 6, 383),
            (16, 2, 512),
            (17, 5, 129),
            (17, 3, 2200),
            (9, 3, 4096),
            // Several column chunks, visited row by row and chunk by chunk.
            (1, 3, 13000),
            (4, 9, 13000),
        ] {
            for (mode, block_scales) in
                [(ActQuant::Token, false), (ActQuant::Token, true), (ActQuant::Block, false), (ActQuant::Block, true)]
            {
                seed += 2;
                let w = random_ternary(rows, cols, block_scales, seed);
                let x = QuantizedRows::quantize_with(&randn_vec(tokens * cols, seed + 7), cols, mode);
                let want = int8_reference(&x, &w);
                let mut got = vec![0.0; tokens * rows];
                matmul_i8_with(isa, &x, &w, &mut got);
                let what = format!("{isa:?}, {tokens}×{cols} → {rows}, {mode:?}, block scales {block_scales}");
                if blockwise(&x, &w) {
                    // `f32` sums of `cols / 128` scaled block products.
                    assert_close(&got, &want, 1e-5 * (cols / 1024).max(1) as f32);
                } else {
                    // One integer sum per output, scaled the same way: bit-exact.
                    assert_eq!(got, want, "{what}");
                }
                let grouped = matmul_i8_grouped_with(isa, &[(&x, &w), (&x, &w)]);
                assert!(grouped.iter().all(|y| y == &got), "{what}: grouped");
            }
        }
    }
}

#[test]
fn tokens_of_a_batch_match_single_tokens_exactly() {
    // Speculative verification must reproduce batch-1 decoding bit for bit,
    // whatever the tiles, column chunks and visiting order.
    for isa in Isa::available() {
        for (cols, block_scales) in [(300, true), (6144, true), (6200, false), (17408, true)] {
            let w = random_ternary(9, cols, block_scales, cols as u64);
            for (tokens, mode) in [(2, ActQuant::Block), (5, ActQuant::Block), (7, ActQuant::Token)] {
                let xs = randn_vec(tokens * cols, 3);
                let mut batch = vec![0.0; tokens * w.rows()];
                matmul_i8_with(isa, &QuantizedRows::quantize_with(&xs, cols, mode), &w, &mut batch);
                for (t, want) in batch.chunks(w.rows()).enumerate() {
                    let mut one = vec![0.0; w.rows()];
                    matmul_i8_with(isa, &QuantizedRows::quantize_with(&xs[t * cols..(t + 1) * cols], cols, mode), &w, &mut one);
                    assert_eq!(one, want, "{isa:?}, {cols} columns, token {t} of {tokens}, {mode:?}");
                }
            }
        }
    }
}

/// Every x86 kernel sums the same lanes in the same order, so a model gives
/// the same logits on any of these CPUs.
#[cfg(target_arch = "x86_64")]
#[test]
fn simd_isas_agree_bit_for_bit() {
    let isas: Vec<Isa> = Isa::available().into_iter().filter(|isa| isa.avx2()).collect();
    for (rows, cols, block_scales) in [(1, 2048, true), (33, 2048, true), (24, 640, true), (17, 2048, false), (9, 17408, true)] {
        let w = random_ternary(rows, cols, block_scales, cols as u64);
        for tokens in [1, 2, 3, 4, 7] {
            for mode in [ActQuant::Token, ActQuant::Block] {
                let x = QuantizedRows::quantize_with(&randn_vec(tokens * cols, 5), cols, mode);
                let outputs = |isa: &Isa| {
                    let mut y = vec![0.0; tokens * rows];
                    matmul_i8_with(*isa, &x, &w, &mut y);
                    y.into_iter().map(f32::to_bits).collect::<Vec<_>>()
                };
                let all: Vec<_> = isas.iter().map(outputs).collect();
                assert!(all.windows(2).all(|y| y[0] == y[1]), "{isas:?}: {tokens}×{cols} → {rows}, {mode:?}, block scales {block_scales}");
            }
        }
    }
}

#[test]
fn unsupported_isas_are_refused() {
    #[cfg(target_arch = "x86_64")]
    let all = [Isa::Scalar, Isa::Avx2, Isa::AvxVnni, Isa::Avx512Vnni];
    #[cfg(target_arch = "aarch64")]
    let all = [Isa::Scalar, Isa::Neon, Isa::NeonDot];
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let all = [Isa::Scalar];
    let row = [0u8; PLANAR_BLOCK_BYTES];
    let x = [1i8; PLANAR_BLOCK];
    for isa in all {
        assert_eq!(isa.supported(), Isa::available().contains(&isa));
        let run = || planar2::sums(isa, &row, &[&x], &mut [0]);
        assert_eq!(std::panic::catch_unwind(run).is_ok(), isa.supported(), "{isa:?}");
    }
}

#[test]
fn planar_f32_dot_matches_scalar_and_decoded() {
    for cols in [1, 100, 128, 256, 300] {
        let w = random_matrix(2, cols, 41);
        let x = randn_vec(cols, 42);
        let mut row = vec![0i8; cols];
        w.decode_row(1, &mut row);
        let want: f32 = x.iter().zip(&row).map(|(&a, &b)| a * b as f32).sum();
        assert!((dot_planar2_f32(&x, w.row(1)) - want).abs() < 1e-4, "cols {cols}");
        assert!((dot_planar2_f32_scalar(&x, w.row(1)) - want).abs() < 1e-4, "cols {cols}");
    }
}

#[test]
fn i8_kernel_matches_fake_quant_reference() {
    let (tokens, out, inp) = (4, 19, 70);
    let w = random_matrix(out, inp, 9);
    let x = randn_vec(tokens * inp, 10);
    let mut xf = vec![0.0; x.len()];
    for (src, dst) in x.chunks(inp).zip(xf.chunks_mut(inp)) {
        crate::quant::fake_quantize_row_i8(src, dst);
    }
    let q = QuantizedRows::quantize(&x, inp);
    for layout in [TernaryLayout::Planar2, TernaryLayout::OneHot3] {
        let mut y = vec![0.0; tokens * out];
        matmul_i8(&q, &w.to_layout(layout), &mut y);
        assert_close(&y, &reference(&xf, tokens, &w), 1e-4);
    }
}

#[test]
fn transposed_kernel_matches_reference() {
    let (tokens, out, inp) = (5, 12, 9);
    let w = random_matrix(out, inp, 13);
    let dy = randn_vec(tokens * out, 14);
    let mut dx = vec![0.0; tokens * inp];
    matmul_transposed_f32(&dy, tokens, &w, &mut dx);
    assert_close(&dx, &naive_matmul(&dy, &w.to_f32(), tokens, out, inp), 1e-4);
}

#[test]
fn tiled_transposed_kernel_matches_row_kernel_on_every_isa() {
    let mut seed = 300;
    for isa in Isa::available() {
        // Odd shapes: partial panels, tiles and depth steps; several row and column tasks.
        for &(tokens, out, inp) in
            &[(1, 1, 1), (5, 12, 9), (7, 33, 300), (13, 300, 129), (6, 257, 16), (130, 9, 383), (3, 700, 2100), (250, 70, 40)]
        {
            for block_scales in [false, true] {
                seed += 3;
                let w = random_ternary(out, inp, block_scales, seed);
                let dy = randn_vec(tokens * out, seed + 1);
                let start = randn_vec(tokens * inp, seed + 2);
                let mut want = start.clone();
                matmul_transposed_rows(&dy, tokens, &w, &mut want);
                let mut got = start;
                matmul_transposed_with(isa, &dy, tokens, &w, &mut got);
                // Relative to the largest gradient: only the order of the sums differs.
                let peak = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let err = got.iter().zip(&want).fold(0.0f32, |m, (g, w)| m.max((g - w).abs()));
                assert!(err <= 1e-5 * peak, "{isa:?}, {tokens}×{out} → {inp}, block scales {block_scales}: error {err} of {peak}");
                let mut onehot = vec![0.0; tokens * inp];
                matmul_transposed_with(isa, &dy, tokens, &w.to_layout(TernaryLayout::OneHot3), &mut onehot);
                let mut rows = vec![0.0; tokens * inp];
                matmul_transposed_rows(&dy, tokens, &w, &mut rows);
                assert_eq!(onehot, rows, "{isa:?}: other layouts take the row kernel");
            }
        }
    }
}

#[test]
fn tiled_transposed_kernel_decodes_panels_for_every_micro_kernel() {
    use crate::kernels::{half, tiled::Kernel};
    // Every pairing of panel decoder and micro-kernel, including the scalar
    // decoder under the best kernel that AArch64 runs.
    let decoders = if half::has_simd() { vec![false, true] } else { vec![false] };
    for &(tokens, out, inp) in &[(5, 12, 9), (7, 33, 300), (130, 300, 2100), (3, 700, 129)] {
        let w = random_ternary(out, inp, true, 400 + tokens as u64);
        let dy = randn_vec(tokens * out, 401);
        let start = randn_vec(tokens * inp, 402);
        let mut want = start.clone();
        matmul_transposed_rows(&dy, tokens, &w, &mut want);
        let peak = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        for &kernel in Kernel::ALL {
            for &simd in &decoders {
                let mut got = start.clone();
                matmul_transposed_tiled(&dy, tokens, &w, &mut got, kernel, simd);
                let err = got.iter().zip(&want).fold(0.0f32, |m, (g, w)| m.max((g - w).abs()));
                assert!(err <= 1e-5 * peak, "{kernel:?}, simd decode {simd}, {tokens}×{out} → {inp}: error {err} of {peak}");
            }
        }
    }
}

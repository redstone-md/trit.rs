use super::config::erf;
use super::*;
use crate::image::ImagePatches;
use crate::kernels::softmax::softmax_inplace;
use crate::nn::InitBuilder;
use crate::testing::{randn_vec, tiny_vision_config};

fn tower() -> VisionModel {
    crate::rng::manual_seed(31);
    VisionModel::build(tiny_vision_config(false).vision.unwrap(), &mut InitBuilder, VISUAL).unwrap()
}

#[test]
fn erf_and_gelu_are_accurate() {
    for (x, want) in [(0.0, 0.0), (0.5, 0.520_499_9), (1.0, 0.842_700_8), (-2.0, -0.995_322_3), (3.5, 0.999_999_3), (-6.0, -1.0)] {
        assert!((erf(x) - want).abs() < 2e-7, "erf({x}) = {}", erf(x));
    }
    // gelu_pytorch_tanh at a few points (torch reference values).
    for (x, want) in [(1.0, 0.841_191_9), (-0.5, -0.154_286), (3.0, 2.996_363_6), (-40.0, 0.0)] {
        assert!((VisionActivation::GeluTanh.apply(x) - want).abs() < 1e-6, "gelu_tanh({x})");
    }
    assert!((VisionActivation::Gelu.apply(1.0) - 0.841_344_8).abs() < 1e-6);
}

#[test]
fn encoder_output_has_one_row_per_merge_window() {
    let t = tower();
    let c = t.config().clone();
    let (gh, gw) = (4, 6);
    let image = ImagePatches { pixels: randn_vec(gh * gw * c.patch_dim(), 1), grid_h: gh, grid_w: gw, merge: 2, hash: 0 };
    let out = t.encode(&image).unwrap();
    assert_eq!(out.len(), gh * gw / 4 * c.out_hidden_size);
    assert!(out.iter().all(|v| v.is_finite()));
    // Wrong sizes are refused.
    assert!(t.encode(&ImagePatches { grid_w: 5, ..image.clone() }).is_err());
    assert!(t.encode(&ImagePatches { pixels: vec![0.0; 3], ..image }).is_err());
    let names = t.parameter_names();
    for name in ["pos_embed.weight", "patch_embed.proj.bias", "blocks.0.attn.qkv.weight", "blocks.0.norm2.bias", "merger.linear_fc2.weight"]
    {
        assert!(names.contains(&name.to_string()), "{name}");
    }
    assert_eq!(t.num_parameters(), c.num_params());
}

#[test]
fn blocked_attention_matches_a_naive_one() {
    let t = tower();
    let attn = &t.blocks[0].attn;
    let (n, h, d) = (37, attn.heads, attn.head_dim);
    let x = randn_vec(n * h * d, 2);
    // Positions (0, 0) do not rotate.
    let rotary = Rotary::new(&vec![(0, 0); n], d, 10_000.0);
    let got = attn.forward(&x, n, &rotary);
    let qkv = attn.qkv.forward(&x, n);
    let w = h * d;
    let mut out = vec![0.0; n * w];
    for head in 0..h {
        for i in 0..n {
            let q = &qkv[i * 3 * w + head * d..][..d];
            let mut p: Vec<f32> = (0..n)
                .map(|j| q.iter().zip(&qkv[j * 3 * w + w + head * d..][..d]).map(|(a, b)| a * b).sum::<f32>() / (d as f32).sqrt())
                .collect();
            softmax_inplace(&mut p);
            for (j, pj) in p.iter().enumerate() {
                for k in 0..d {
                    out[i * w + head * d + k] += pj * qkv[j * 3 * w + 2 * w + head * d + k];
                }
            }
        }
    }
    crate::testing::assert_close(&got, &attn.proj.forward(&out, n), 1e-4);
}

#[test]
fn position_table_is_resampled_with_aligned_corners() {
    // 4 entries onto 7: the ends map onto the ends, the middle halfway.
    let taps = axis_taps(7, 4);
    assert_eq!(taps[0], [(0, 1.0), (1, 0.0)]);
    assert_eq!(taps[6], [(3, 1.0), (3, 0.0)]);
    assert_eq!(taps[3], [(1, 0.5), (2, 0.5)]);
    assert_eq!(axis_taps(1, 4), vec![[(0, 1.0), (1, 0.0)]]);
}

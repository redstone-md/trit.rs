//! Image prompts: expansion, M-RoPE positions, prefix reuse and generation.

use super::*;

fn patches(grid_h: usize, grid_w: usize, hash: u64) -> Arc<ImagePatches> {
    Arc::new(ImagePatches { pixels: Vec::new(), grid_h, grid_w, merge: 2, hash })
}

#[test]
fn expansion_widens_each_placeholder() {
    let (a, b) = (patches(4, 6, 1), patches(2, 2, 2));
    let p = MultimodalPrompt::expand(&[5, 9, 6, 7, 9, 8], &[a, b], 9).unwrap();
    assert_eq!(p.ids, [5, 9, 9, 9, 9, 9, 9, 6, 7, 9, 8]);
    assert_eq!(p.images.iter().map(|s| (s.start, s.len())).collect::<Vec<_>>(), [(1, 6), (9, 1)]);
    assert!(MultimodalPrompt::expand(&[5, 9, 9], &[patches(2, 2, 1)], 9).is_err());
}

#[test]
fn positions_follow_the_merged_grid() {
    // Text, a 2×3 merged image, text (as transformers' get_rope_index).
    let img = ImageSpan { start: 2, patches: patches(4, 6, 1) };
    let (pos, next) = rope_positions(10, &[img], 0);
    let want: Vec<[u32; 3]> =
        vec![[0, 0, 0], [1, 1, 1], [2, 2, 2], [2, 2, 3], [2, 2, 4], [2, 3, 2], [2, 3, 3], [2, 3, 4], [5, 5, 5], [6, 6, 6]];
    assert_eq!(pos, want);
    assert_eq!(next, 7);
    // Text only: consecutive positions from the start.
    let (pos, next) = rope_positions(3, &[], 40);
    assert_eq!((pos, next), (vec![[40; 3], [41; 3], [42; 3]], 43));
}

#[test]
fn prefixes_stop_before_a_different_image() {
    let history = [ImageSpan { start: 3, patches: patches(2, 4, 7) }];
    let same = [ImageSpan { start: 3, patches: patches(2, 4, 7) }];
    let other = [ImageSpan { start: 3, patches: patches(2, 4, 8) }];
    assert_eq!(matching_prefix(&history, 10, &same), 10);
    assert_eq!(matching_prefix(&history, 10, &other), 3);
    assert_eq!(matching_prefix(&history, 10, &[]), 3);
    // A prefix ending inside the image cannot keep it.
    assert_eq!(matching_prefix(&history, 4, &same), 3);
    assert_eq!(matching_prefix(&history, 2, &other), 2);
    // An image only the new prompt has also ends the reusable prefix.
    assert_eq!(matching_prefix(&[], 10, &same), 3);
    assert_eq!(boundary_at_or_before(&history, 4), 3);
    assert_eq!(boundary_at_or_before(&history, 5), 5);
}

mod generation {
    use super::*;
    use crate::data::Tokens;
    use crate::dtype::DType;
    use crate::inference::{GenerationConfig, Generator, SamplingConfig};
    use crate::models::Transformer;
    use crate::nn::Positions;
    use crate::tensor::{NoGradGuard, Tensor};
    use crate::testing::{png, tiny_vision_config};

    /// A preprocessed test image: a colour ramp shifted by `seed`.
    fn image(model: &Transformer, width: u32, height: u32, seed: u8) -> Arc<ImagePatches> {
        let file = png(width, height, |x, y| [(x * 8) as u8 ^ seed, (y * 8) as u8, seed.wrapping_mul(3)]);
        Arc::new(model.vision().unwrap().config().processor(None).load(&file).unwrap())
    }

    /// `before`, an image and `after`, tokenized as bytes, then widened.
    fn prompt(model: &Transformer, before: &str, img: &Arc<ImagePatches>, after: &str) -> MultimodalPrompt {
        let v = model.vision().unwrap().config();
        let mut ids: Vec<u32> = before.bytes().map(u32::from).collect();
        ids.extend([v.vision_start_token_id, v.image_token_id, v.vision_end_token_id]);
        ids.extend(after.bytes().map(u32::from));
        MultimodalPrompt::expand(&ids, std::slice::from_ref(img), v.image_token_id).unwrap()
    }

    /// Logits at every position without a cache.
    fn reference(model: &Transformer, p: &MultimodalPrompt) -> Vec<f32> {
        let _no_grad = NoGradGuard::new();
        let h = model.config().hidden_size;
        let x = model.embed(&Tokens::single(&p.ids));
        let mut data = x.to_vec();
        for s in &p.images {
            let e = model.vision().unwrap().encode(&s.patches).unwrap();
            data[s.start * h..s.end() * h].copy_from_slice(&e);
        }
        let (pos, _) = rope_positions(p.ids.len(), &p.images, 0);
        model.logits(&model.forward_embedded(Tensor::from_vec(data, x.shape().clone()), &Positions::Grid(&pos), None)).to_vec()
    }

    fn greedy(n: usize) -> GenerationConfig {
        GenerationConfig { max_new_tokens: n, sampling: SamplingConfig::greedy(), ..Default::default() }
    }

    #[test]
    fn cached_feeding_matches_the_full_forward() {
        for hybrid in [false, true] {
            crate::rng::manual_seed(21);
            let model = Transformer::new(tiny_vision_config(hybrid)).unwrap();
            let img = image(&model, 30, 20, 5);
            // 32×16 after resizing (20 / 8 = 2.5 rounds to even): a 2×4 grid of merged tokens.
            assert_eq!((img.grid_h, img.grid_w, img.tokens()), (4, 8, 8));
            let p = prompt(&model, "see ", &img, " now tell");
            let full = reference(&model, &p);
            let vocab = model.config().vocab_size;
            let mut g = Generator::with_cache(&model, 64, DType::F32).unwrap();
            assert_eq!(g.resume_with_images(&p.ids, &p.images), 0);
            // The prompt in two feeds (the image in the first), then token by token.
            let split = p.images[0].end() + 2;
            let mut got = vec![g.feed(&p.ids[..split]).unwrap()];
            for &t in &p.ids[split..] {
                got.push(g.feed(&[t]).unwrap());
            }
            for (i, logits) in got.iter().enumerate() {
                let at = split - 1 + i;
                let want = &full[at * vocab..(at + 1) * vocab];
                assert!(crate::stats::all_close(logits, want, 1e-4, 1e-4), "hybrid {hybrid}, position {at}");
            }
        }
    }

    #[test]
    fn a_different_image_never_reuses_the_cached_one() {
        crate::rng::manual_seed(22);
        let model = Transformer::new(tiny_vision_config(false)).unwrap();
        let (a, b) = (image(&model, 30, 20, 5), image(&model, 30, 20, 77));
        assert_eq!((a.tokens(), a.merged_grid()), (b.tokens(), b.merged_grid()));
        let (pa, pb) = (prompt(&model, "img ", &a, " what?"), prompt(&model, "img ", &b, " what?"));
        // Identical token ids: only the image content differs.
        assert_eq!(pa.ids, pb.ids);
        let cfg = greedy(4);
        let fresh = |p: &MultimodalPrompt| {
            let mut g = Generator::with_cache(&model, 64, DType::F32).unwrap();
            g.resume_with_images(&p.ids, &p.images);
            g.generate(&p.ids, &cfg, |_| true).unwrap().tokens
        };
        let mut g = Generator::with_cache(&model, 64, DType::F32).unwrap();
        g.resume_with_images(&pa.ids, &pa.images);
        g.generate(&pa.ids, &cfg, |_| true).unwrap();
        // Another image: the cache is kept only up to the image.
        let n = g.resume_with_images(&pb.ids, &pb.images);
        assert_eq!(n, pb.images[0].start);
        assert_eq!(g.generate(&pb.ids[n..], &cfg, |_| true).unwrap().tokens, fresh(&pb));
        // The same image again: everything but the last token is reused.
        let n = g.resume_with_images(&pb.ids, &pb.images);
        assert_eq!(n, pb.ids.len() - 1);
        assert_eq!(g.generate(&pb.ids[n..], &cfg, |_| true).unwrap().tokens, fresh(&pb));
        // A text prompt with the same pad tokens cannot reuse the image either.
        assert_eq!(g.resume_from(&pb.ids), pb.images[0].start);
    }

    #[test]
    fn reusing_a_prefix_past_an_image_keeps_its_positions() {
        // Pure attention: the cache is cut exactly where the prompts diverge,
        // after the image but before the end of the feed that held it.
        crate::rng::manual_seed(24);
        let model = Transformer::new(tiny_vision_config(false)).unwrap();
        let vocab = model.config().vocab_size;
        let img = image(&model, 30, 20, 5);
        let pa = prompt(&model, "img ", &img, " what is it?");
        let mut g = Generator::with_cache(&model, 64, DType::F32).unwrap();
        g.resume_with_images(&pa.ids, &pa.images);
        let first = g.feed(&pa.ids).unwrap();
        let check = |g: &mut Generator, p: &MultimodalPrompt, what: &str| {
            let n = g.resume_with_images(&p.ids, &p.images);
            assert!(n >= p.images[0].end() && n < p.ids.len(), "{what}: kept {n}");
            let full = reference(&model, p);
            for (at, &t) in p.ids.iter().enumerate().skip(n) {
                let logits = g.feed(&[t]).unwrap();
                assert!(crate::stats::all_close(&logits, &full[at * vocab..(at + 1) * vocab], 1e-4, 1e-4), "{what}, position {at}");
            }
        };
        // Another question about the same image.
        check(&mut g, &prompt(&model, "img ", &img, " what colour?"), "new question");
        // The same prompt resent: all but its last token reused.
        let mut g = Generator::with_cache(&model, 64, DType::F32).unwrap();
        g.resume_with_images(&pa.ids, &pa.images);
        g.feed(&pa.ids).unwrap();
        check(&mut g, &pa, "resend");
        let n = g.resume_with_images(&pa.ids, &pa.images);
        assert!(crate::stats::all_close(&g.feed(&pa.ids[n..]).unwrap(), &first, 1e-4, 1e-4));
    }

    #[test]
    fn text_only_prompts_are_unchanged_and_images_need_a_tower() {
        let mut text = tiny_vision_config(false);
        text.vision = None;
        crate::rng::manual_seed(23);
        let plain = Transformer::new(text).unwrap();
        crate::rng::manual_seed(23);
        let model = Transformer::new(tiny_vision_config(false)).unwrap();
        let ids = [104u32, 105, 33, 10, 7];
        let cfg = greedy(5);
        let run = |m: &Transformer| Generator::with_cache(m, 64, DType::F32).unwrap().generate(&ids, &cfg, |_| true).unwrap().tokens;
        assert_eq!(run(&model), run(&plain));
        // A text model refuses images.
        let img = image(&model, 16, 16, 1);
        let p = prompt(&model, "x", &img, "y");
        let mut g = Generator::with_cache(&plain, 64, DType::F32).unwrap();
        g.resume_with_images(&p.ids, &p.images);
        assert!(g.feed(&p.ids).unwrap_err().to_string().contains("no vision tower"));
    }

    #[test]
    fn speculative_decoding_after_an_image_matches_plain_decoding() {
        use crate::inference::{Drafter, MtpDrafter, SpeculationConfig, Speculator};
        use crate::models::TransformerConfig;
        for hybrid in [false, true] {
            crate::rng::manual_seed(24);
            let model = Transformer::new(TransformerConfig { mtp_layers: 1, ..tiny_vision_config(hybrid) }).unwrap();
            let img = image(&model, 30, 20, 9);
            let p = prompt(&model, "see ", &img, " ab ab ab ab");
            let cfg = greedy(12);
            // Without guesses, with prompt lookup, with the prediction head.
            let run = |lookup: Option<usize>, head: bool| {
                let mut g = Generator::with_cache(&model, 96, DType::F32).unwrap();
                if lookup.is_some() || head {
                    let spec = SpeculationConfig { max_draft: 4, lookup, adaptive: false };
                    let drafter = head.then(|| Drafter::Mtp(MtpDrafter::new(&model, 96, DType::F32).unwrap()));
                    g.set_speculator(Some(Speculator::new(spec, drafter).unwrap())).unwrap();
                }
                g.resume_with_images(&p.ids, &p.images);
                g.generate(&p.ids, &cfg, |_| true).unwrap()
            };
            let plain = run(None, false);
            for (lookup, head) in [(Some(1), false), (None, true)] {
                let fast = run(lookup, head);
                assert_eq!(fast.tokens, plain.tokens, "hybrid: {hybrid}, head: {head}");
                assert!(fast.stats.draft_tokens > 0, "hybrid: {hybrid}, head: {head}");
            }
        }
    }
}

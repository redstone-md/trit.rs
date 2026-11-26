//! Prompts with images for vision-language models (Qwen3.5 family).
//!
//! An image enters the prompt as `<|vision_start|>`, one `<|image_pad|>`
//! per merged token and `<|vision_end|>`. While the prompt is fed, the token
//! embeddings of the pad tokens are replaced by the vision tower's outputs,
//! and every token gets a `[t, h, w]` rotary position (M-RoPE): text tokens
//! `(p, p, p)`, an image's tokens `(p, p + row, p + column)` on its merged
//! grid, and the text after an image continues at `p + max(rows, columns)`.
//! Positions therefore fall behind cache indices; the KV cache tracks the
//! difference ([`crate::models::KvCache::next_position`]).
//!
//! Pad tokens are identical for every image, so the generator remembers
//! which image (by content hash) fills which span of its history: a resent
//! conversation reuses the cache through an image only if it is the same.

use std::sync::Arc;
use std::time::Instant;

use super::{Generator, PREFILL_CHUNK};
use crate::data::Tokens;
use crate::image::ImagePatches;
use crate::models::{Transformer, VisionConfig};
use crate::nn::Positions;
use crate::tensor::{NoGradGuard, Tensor};
use crate::tokenizer::Tokenizer;
use crate::{bail, Result, TritError};

/// Chat-template text of one image (as Qwen3.5's template renders it);
/// [`MultimodalPrompt::expand`] widens its single pad token to the image's size.
pub const IMAGE_PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// Encoded images kept for reuse (e.g. when a hybrid model must recompute a prompt).
const ENCODED_CACHE: usize = 4;

/// An image occupying `patches.tokens()` pad tokens from `start`.
#[derive(Debug, Clone)]
pub struct ImageSpan {
    pub start: usize,
    pub patches: Arc<ImagePatches>,
}

impl ImageSpan {
    pub fn len(&self) -> usize {
        self.patches.tokens()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn end(&self) -> usize {
        self.start + self.len()
    }

    fn same_as(&self, other: &Self) -> bool {
        self.start == other.start && self.patches.hash == other.patches.hash && self.len() == other.len()
    }
}

/// Token ids together with the images that fill their pad tokens.
#[derive(Debug, Clone, Default)]
pub struct MultimodalPrompt {
    pub ids: Vec<u32>,
    /// Ordered, non-overlapping spans of `ids`.
    pub images: Vec<ImageSpan>,
}

impl MultimodalPrompt {
    /// A prompt without images.
    pub fn text(ids: Vec<u32>) -> Self {
        Self { ids, images: Vec::new() }
    }

    /// Tokenize `text`, in which [`IMAGE_PLACEHOLDER`]s stand for `images`
    /// in order, for a model with the vision tower `vision` (if any).
    pub fn from_text(tokenizer: &dyn Tokenizer, text: &str, images: &[Arc<ImagePatches>], vision: Option<&VisionConfig>) -> Result<Self> {
        let ids = tokenizer.encode_prompt(text)?;
        match vision {
            Some(v) => Self::expand(&ids, images, v.image_token_id),
            None if images.is_empty() => Ok(Self::text(ids)),
            None => Err(no_vision()),
        }
    }

    /// Widen every `image_token` of `ids` (one per image, as rendered with
    /// [`IMAGE_PLACEHOLDER`]) to the token count of the next of `images`.
    pub fn expand(ids: &[u32], images: &[Arc<ImagePatches>], image_token: u32) -> Result<Self> {
        let found = ids.iter().filter(|&&t| t == image_token).count();
        if found != images.len() {
            bail!(Config, "the prompt has {found} image placeholders for {} images", images.len());
        }
        let mut out = Self { ids: Vec::with_capacity(ids.len() + images.iter().map(|i| i.tokens()).sum::<usize>()), images: Vec::new() };
        let mut next = images.iter();
        for &t in ids {
            if t == image_token {
                let patches = next.next().expect("counted above").clone();
                out.images.push(ImageSpan { start: out.ids.len(), patches: patches.clone() });
                out.ids.extend(std::iter::repeat_n(image_token, patches.tokens()));
            } else {
                out.ids.push(t);
            }
        }
        Ok(out)
    }
}

/// The error for images sent to a model without a vision tower.
pub fn no_vision() -> TritError {
    TritError::config(
        "this model has no vision tower and cannot read images (convert a vision-language checkpoint with its vision weights)",
    )
}

/// `[t, h, w]` positions of `len` tokens whose first has position `start`,
/// with `images` (spans relative to the first token) on their merged grids;
/// also the position of the token after them.
pub fn rope_positions(len: usize, images: &[ImageSpan], start: usize) -> (Vec<[u32; 3]>, usize) {
    let mut out = Vec::with_capacity(len);
    let (mut p, mut images) = (start, images.iter().peekable());
    while out.len() < len {
        match images.peek() {
            Some(img) if img.start == out.len() => {
                let (rows, cols) = img.patches.merged_grid();
                for k in 0..img.len().min(len - out.len()) {
                    out.push([p as u32, (p + k / cols) as u32, (p + k % cols) as u32]);
                }
                p += rows.max(cols);
                images.next();
            }
            _ => {
                out.push([p as u32; 3]);
                p += 1;
            }
        }
    }
    (out, p)
}

/// Images of a generator's context: those in its history, those of the
/// tokens it feeds next, and recently computed embeddings.
#[derive(Default)]
pub(super) struct VisionState {
    /// Spans of the history (absolute indices).
    history: Vec<ImageSpan>,
    /// Spans of tokens not fed yet (absolute indices).
    pending: Vec<ImageSpan>,
    /// `(content hash, embeddings)`, most recent last.
    encoded: Vec<(u64, Arc<Vec<f32>>)>,
    /// Time spent in the vision tower since last taken.
    encode_secs: f64,
}

impl VisionState {
    pub(super) fn clear(&mut self) {
        self.history.clear();
        self.pending.clear();
    }

    pub(super) fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Seconds spent encoding images since the last call.
    pub(super) fn take_encode_secs(&mut self) -> f64 {
        std::mem::take(&mut self.encode_secs)
    }

    /// Spans of the history.
    pub(super) fn history(&self) -> &[ImageSpan] {
        &self.history
    }

    /// Replace the history by `spans` (absolute, ordered) and forget queued images.
    pub(super) fn set_history(&mut self, spans: Vec<ImageSpan>) {
        self.history = spans;
        self.pending.clear();
    }

    /// Forget the history after `len` tokens and any queued images.
    pub(super) fn truncate(&mut self, len: usize) {
        self.history.retain(|s| s.end() <= len);
        self.pending.clear();
    }

    /// Queue `images` (absolute spans) for the tokens fed next.
    pub(super) fn queue(&mut self, images: impl IntoIterator<Item = ImageSpan>) {
        self.pending.extend(images);
        self.pending.sort_by_key(|s| s.start);
    }

    /// Embeddings of `patches`, from the cache or the vision tower.
    fn embeddings(&mut self, model: &Transformer, patches: &ImagePatches) -> Result<Arc<Vec<f32>>> {
        if let Some(i) = self.encoded.iter().position(|(h, _)| *h == patches.hash) {
            let entry = self.encoded.remove(i);
            self.encoded.push(entry.clone());
            return Ok(entry.1);
        }
        let vision = model.vision().ok_or_else(no_vision)?;
        let t0 = Instant::now();
        let e = Arc::new(vision.encode(patches)?);
        self.encode_secs += t0.elapsed().as_secs_f64();
        if self.encoded.len() == ENCODED_CACHE {
            self.encoded.remove(0);
        }
        self.encoded.push((patches.hash, e.clone()));
        Ok(e)
    }
}

/// The part of a common token prefix of length `common` of a context whose
/// images are `history` that may be reused when the new prompt has `images`:
/// it ends before the first image (of either side) that is not the same
/// picture at the same place.
fn matching_prefix(history: &[ImageSpan], common: usize, images: &[ImageSpan]) -> usize {
    let mismatch = |mine: &[ImageSpan], theirs: &[ImageSpan]| {
        mine.iter().filter(|s| s.start < common && (common < s.end() || !theirs.iter().any(|o| o.same_as(s)))).map(|s| s.start).min()
    };
    [mismatch(history, images), mismatch(images, history), Some(common)].into_iter().flatten().min().unwrap_or(common)
}

/// The largest length `≤ len` that does not end inside an image of `history`.
fn boundary_at_or_before(history: &[ImageSpan], len: usize) -> usize {
    history.iter().find(|s| s.start < len && len < s.end()).map_or(len, |s| s.start)
}

/// Length of the longest prefix of `tokens` with images `history` and of
/// `ids` with `images` that is the same: same tokens, and any image in it
/// the same picture at the same place.
pub(super) fn shared_prefix(tokens: &[u32], history: &[ImageSpan], ids: &[u32], images: &[ImageSpan]) -> usize {
    let common = tokens.iter().zip(ids).take_while(|(a, b)| a == b).count();
    matching_prefix(history, common, images)
}

/// Length of the longest prefix of a prompt `ids` with `images` that a
/// context of `tokens` with images `history` can resume from, where
/// `reachable(n)` is the prefix of at most `n` tokens the context can
/// return to (see [`crate::models::KvCache::reachable`]). An image is kept
/// whole or not at all, and at least one prompt token is always left to
/// feed, so that logits for the next token exist.
pub(super) fn reusable_prefix(
    tokens: &[u32],
    history: &[ImageSpan],
    ids: &[u32],
    images: &[ImageSpan],
    reachable: impl Fn(usize) -> usize,
) -> usize {
    let mut keep = shared_prefix(tokens, history, ids, images).min(ids.len().saturating_sub(1));
    loop {
        let at = boundary_at_or_before(history, reachable(keep));
        if at == keep {
            return keep;
        }
        keep = at;
    }
}

impl Generator<'_> {
    /// [`Generator::resume_from`] for a prompt `ids` with `images`: the
    /// cached prefix extends through an image only if it holds the same
    /// image, and the prompt's remaining images are queued for the tokens
    /// fed next (`ids[n..]` for the returned `n`).
    pub fn resume_with_images(&mut self, ids: &[u32], images: &[ImageSpan]) -> usize {
        let keep = self.reusable(ids, images);
        // The prediction head keeps what the model's hidden states up to
        // here gave; past it they may differ although the tokens do not.
        self.forget_from(shared_prefix(&self.history, self.vision.history(), ids, images));
        self.keep_prefix(keep);
        self.vision.queue(images.iter().filter(|s| s.start >= keep).cloned());
        keep
    }

    /// Length of the prefix [`Generator::resume_with_images`] would keep.
    pub fn reusable(&self, ids: &[u32], images: &[ImageSpan]) -> usize {
        reusable_prefix(&self.history, self.vision.history(), ids, images, |n| self.cache.reachable(n))
    }

    /// Queue `images`, spans of the tokens that will be fed next (relative to
    /// them), e.g. a chat turn appended to the conversation.
    pub fn attach_images(&mut self, images: &[ImageSpan]) {
        let base = self.history.len();
        self.vision.queue(images.iter().map(|s| ImageSpan { start: base + s.start, patches: s.patches.clone() }));
    }

    /// The vision tower's settings, if the model reads images.
    pub fn vision_config(&self) -> Option<&VisionConfig> {
        self.model.vision().map(|v| v.config())
    }

    /// [`Generator::run`] when queued images fall into `tokens`: their pad
    /// tokens take the image embeddings and all tokens get M-RoPE positions.
    pub(super) fn feed_multimodal(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        let base = self.history.len();
        let end = base + tokens.len();
        let (images, rest): (Vec<ImageSpan>, Vec<ImageSpan>) =
            std::mem::take(&mut self.vision.pending).into_iter().partition(|s| s.start < end);
        self.vision.pending = rest;
        if images.iter().any(|s| s.start < base || s.end() > end) {
            bail!(Config, "an image does not fit the tokens being fed");
        }
        let local: Vec<ImageSpan> = images.iter().map(|s| ImageSpan { start: s.start - base, patches: s.patches.clone() }).collect();
        let embeddings = local.iter().map(|s| self.vision.embeddings(self.model, &s.patches)).collect::<Result<Vec<_>>>()?;
        let (positions, next) = rope_positions(tokens.len(), &local, self.cache.next_position());
        if next > self.model.config().max_seq_len {
            bail!(Config, "rotary position {next} exceeds the model's {}", self.model.config().max_seq_len);
        }
        let _no_grad = NoGradGuard::new();
        let hidden_size = self.model.config().hidden_size;
        let mut hidden = None;
        for (c, chunk) in tokens.chunks(PREFILL_CHUNK).enumerate() {
            let at = c * PREFILL_CHUNK;
            let x = self.model.embed(&Tokens::single(chunk));
            let x = {
                let mut data = x.to_vec();
                for (span, e) in local.iter().zip(&embeddings) {
                    // Rows of this chunk covered by the image.
                    let (lo, hi) = (span.start.max(at), span.end().min(at + chunk.len()));
                    for t in lo..hi {
                        let row = t - span.start;
                        data[(t - at) * hidden_size..(t - at + 1) * hidden_size]
                            .copy_from_slice(&e[row * hidden_size..(row + 1) * hidden_size]);
                    }
                }
                Tensor::from_vec(data, x.shape().clone())
            };
            let h = self.model.forward_embedded(x, &Positions::Grid(&positions[at..at + chunk.len()]), Some(&mut self.cache));
            self.observe(&tokens[..at + chunk.len()], &h)?;
            hidden = Some(h);
        }
        // A mark right after each image (not only after the whole feed), so
        // cutting the cache anywhere past an image keeps its position offset.
        for s in &local {
            let after = positions.get(s.end()).map_or(next, |p| p[0] as usize);
            self.cache.set_position(base + s.end(), after);
        }
        let hidden = hidden.expect("at least one chunk");
        self.vision.history.extend(images);
        Ok(vec![self.model.logits(&hidden.narrow(1, hidden.size(1) - 1, 1)).to_vec()])
    }
}

#[cfg(test)]
mod tests {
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
        use crate::dtype::DType;
        use crate::inference::{GenerationConfig, SamplingConfig};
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
}

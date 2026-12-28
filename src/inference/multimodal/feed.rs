//! The images of a [`Generator`]'s context, and feeding prompts with them.

use std::sync::Arc;
use std::time::Instant;

use super::{no_vision, reusable_prefix, rope_positions, shared_prefix, ImageSpan};
use crate::data::Tokens;
use crate::image::ImagePatches;
use crate::inference::{Generator, PREFILL_CHUNK};
use crate::models::{Transformer, VisionConfig};
use crate::nn::Positions;
use crate::tensor::{NoGradGuard, Tensor};
use crate::{bail, Result, TritError};

/// Encoded images kept for reuse (e.g. when a hybrid model must recompute a prompt).
const ENCODED_CACHE: usize = 4;

/// Images of a generator's context: those in its history, those of the
/// tokens it feeds next, and recently computed embeddings.
#[derive(Default)]
pub(in crate::inference) struct VisionState {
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
    pub(in crate::inference) fn clear(&mut self) {
        self.history.clear();
        self.pending.clear();
    }

    pub(in crate::inference) fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Seconds spent encoding images since the last call.
    pub(in crate::inference) fn take_encode_secs(&mut self) -> f64 {
        std::mem::take(&mut self.encode_secs)
    }

    /// Spans of the history.
    pub(in crate::inference) fn history(&self) -> &[ImageSpan] {
        &self.history
    }

    /// Replace the history by `spans` (absolute, ordered) and forget queued images.
    pub(in crate::inference) fn set_history(&mut self, spans: Vec<ImageSpan>) {
        self.history = spans;
        self.pending.clear();
    }

    /// Forget the history after `len` tokens and any queued images.
    pub(in crate::inference) fn truncate(&mut self, len: usize) {
        self.history.retain(|s| s.end() <= len);
        self.pending.clear();
    }

    /// Queue `images` (absolute spans) for the tokens fed next.
    pub(in crate::inference) fn queue(&mut self, images: impl IntoIterator<Item = ImageSpan>) {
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

    /// Go back to the first `len` tokens of the history (with their images),
    /// as if the rest had never been fed. With recurrent layers, which can
    /// only return to a checkpoint, the tokens after it are fed again.
    pub fn rewind(&mut self, len: usize) -> Result<()> {
        if len >= self.history.len() {
            return Ok(());
        }
        let ids = self.history[..len].to_vec();
        let images: Vec<ImageSpan> = self.vision.history.iter().filter(|s| s.end() <= len).cloned().collect();
        let keep = self.resume_with_images(&ids, &images);
        if keep < len {
            self.feed(&ids[keep..])?;
        }
        Ok(())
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
    pub(in crate::inference) fn feed_multimodal(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        let base = self.history.len();
        let end = base + tokens.len();
        let (images, rest): (Vec<ImageSpan>, Vec<ImageSpan>) =
            std::mem::take(&mut self.vision.pending).into_iter().partition(|s| s.start < end);
        self.vision.pending = rest;
        if images.iter().any(|s| s.start < base || s.end() > end) {
            bail!(Config, "an image does not fit the tokens being fed");
        }
        let local: Vec<ImageSpan> = images.iter().map(|s| ImageSpan { start: s.start - base, patches: s.patches.clone() }).collect();
        let mut embeddings = Vec::with_capacity(local.len());
        for s in &local {
            embeddings.push(self.vision.embeddings(self.model, &s.patches)?);
            self.go_on_or_back(tokens)?;
        }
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
            if at + chunk.len() < tokens.len() {
                self.go_on_or_back(tokens)?;
            }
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

    /// Report the progress of feeding `tokens` with images. When cancelled,
    /// the context goes back to where the feed started (or to the latest
    /// checkpoint before): the part fed may end inside an image.
    fn go_on_or_back(&mut self, tokens: &[u32]) -> Result<()> {
        if self.go_on(tokens) {
            return Ok(());
        }
        self.spare_start();
        self.cut_back(self.history.len());
        Err(TritError::Cancelled)
    }
}

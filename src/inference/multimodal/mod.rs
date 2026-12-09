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

mod feed;

pub(super) use feed::VisionState;

use std::sync::Arc;

use crate::image::ImagePatches;
use crate::models::VisionConfig;
use crate::tokenizer::Tokenizer;
use crate::{bail, Result, TritError};

/// Chat-template text of one image (as Qwen3.5's template renders it);
/// [`MultimodalPrompt::expand`] widens its single pad token to the image's size.
pub const IMAGE_PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";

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

#[cfg(test)]
mod tests;

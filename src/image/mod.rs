//! Images for vision-language models: decoding ([`decode()`]), Pillow-exact
//! bicubic resizing ([`resize_bicubic`]) and the preprocessing of
//! `transformers`' `Qwen2VLImageProcessor` (used by Qwen2-VL, Qwen3-VL and
//! Qwen3.5): `smart_resize` to multiples of `patch × merge` within a pixel
//! budget, rescaling and normalisation, duplication to the temporal patch
//! size and flattening into patches ordered by merge window.

mod decode;
mod resize;

use std::hash::{Hash, Hasher};

use serde::{Deserialize, Serialize};

pub use decode::decode;
pub use resize::resize_bicubic;

use crate::{bail, Result};

/// Default cap on the resized area of an image: 512 × 512 pixels, at most
/// 256 language-model tokens, which keeps the vision tower and the prefill
/// affordable on a Raspberry Pi.
pub const DEFAULT_MAX_PIXELS: usize = 512 * 512;

/// Largest decoded image accepted, in pixels (a guard against images that
/// decompress to gigabytes).
pub const MAX_DECODED_PIXELS: usize = 1 << 25;

/// An 8-bit RGB image, row-major, 3 bytes per pixel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

/// Image preprocessing settings of a vision tower (`preprocessor_config.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageProcessorConfig {
    /// Smallest resized area (`size.shortest_edge`).
    pub min_pixels: usize,
    /// Largest resized area (`size.longest_edge`).
    pub max_pixels: usize,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
}

impl Default for ImageProcessorConfig {
    /// The settings of Qwen3.5 and the Ternary-Bonsai packs.
    fn default() -> Self {
        Self { min_pixels: 65_536, max_pixels: 16_777_216, image_mean: [0.5; 3], image_std: [0.5; 3] }
    }
}

impl ImageProcessorConfig {
    /// Settings of a `preprocessor_config.json` (missing keys keep the defaults).
    pub fn from_hf(v: &serde_json::Value) -> Self {
        let d = Self::default();
        let pixels =
            |keys: [&str; 2], default: usize| v["size"][keys[0]].as_u64().or_else(|| v[keys[1]].as_u64()).map_or(default, |x| x as usize);
        let triple = |key: &str, default: [f32; 3]| {
            let items: Option<Vec<f32>> = v[key].as_array().map(|a| a.iter().filter_map(|x| x.as_f64().map(|x| x as f32)).collect());
            items.and_then(|a| a.try_into().ok()).unwrap_or(default)
        };
        Self {
            min_pixels: pixels(["shortest_edge", "min_pixels"], d.min_pixels),
            max_pixels: pixels(["longest_edge", "max_pixels"], d.max_pixels),
            image_mean: triple("image_mean", d.image_mean),
            image_std: triple("image_std", d.image_std),
        }
    }
}

/// Preprocessing of one vision tower (see [`crate::models::VisionConfig::processor`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ImageProcessor {
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

/// A preprocessed image: flattened patches and their grid.
#[derive(Debug, Clone, PartialEq)]
pub struct ImagePatches {
    /// `[grid_h · grid_w, channels · temporal · patch · patch]`.
    pub pixels: Vec<f32>,
    /// Patches per column and per row.
    pub grid_h: usize,
    pub grid_w: usize,
    /// Merge window side (2×2 patches become one token).
    pub merge: usize,
    /// Fingerprint of the content, telling apart images with equal grids.
    pub hash: u64,
}

impl ImagePatches {
    /// Language-model tokens of the image (one per merge window).
    pub fn tokens(&self) -> usize {
        self.grid_h * self.grid_w / (self.merge * self.merge)
    }

    /// Merged grid `(rows, columns)` laid out in the language model's positions.
    pub fn merged_grid(&self) -> (usize, usize) {
        (self.grid_h / self.merge, self.grid_w / self.merge)
    }
}

/// `(row, column)` of every patch of a `gh × gw` grid in the processor's
/// order: `merge × merge` windows row by row, the patches of a window row by row.
pub fn patch_positions(gh: usize, gw: usize, merge: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(gh * gw);
    for br in 0..gh / merge {
        for bc in 0..gw / merge {
            for ir in 0..merge {
                for ic in 0..merge {
                    out.push((br * merge + ir, bc * merge + ic));
                }
            }
        }
    }
    out
}

/// `round` as Python's (ties to even).
fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - x.signum()
    } else {
        r
    }
}

/// Height and width closest to `height × width` that are multiples of
/// `factor` with an area within `[min_pixels, max_pixels]` (as `transformers`' `smart_resize`).
pub fn smart_resize(height: usize, width: usize, factor: usize, min_pixels: usize, max_pixels: usize) -> Result<(usize, usize)> {
    let (h, w, f) = (height as f64, width as f64, factor as f64);
    if height == 0 || width == 0 || h.max(w) / h.min(w) > 200.0 {
        bail!(Config, "image of {width}×{height} pixels: the aspect ratio must be below 200");
    }
    let (mut hb, mut wb) = (round_half_even(h / f) * f, round_half_even(w / f) * f);
    if hb * wb > max_pixels as f64 {
        let beta = (h * w / max_pixels as f64).sqrt();
        hb = f.max((h / beta / f).floor() * f);
        wb = f.max((w / beta / f).floor() * f);
    } else if hb * wb < min_pixels as f64 {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        hb = (h * beta / f).ceil() * f;
        wb = (w * beta / f).ceil() * f;
    }
    Ok((hb as usize, wb as usize))
}

impl ImageProcessor {
    /// Side length every resized dimension is a multiple of.
    pub fn factor(&self) -> usize {
        self.patch_size * self.merge_size
    }

    /// Decode a PNG or JPEG file and preprocess it.
    pub fn load(&self, bytes: &[u8]) -> Result<ImagePatches> {
        self.preprocess(&decode(bytes, MAX_DECODED_PIXELS)?)
    }

    /// Resize, normalise and patchify `img`.
    pub fn preprocess(&self, img: &RgbImage) -> Result<ImagePatches> {
        let (height, width) = smart_resize(img.height, img.width, self.factor(), self.min_pixels, self.max_pixels)?;
        let img = resize_bicubic(img, width, height);
        let (p, t, m) = (self.patch_size, self.temporal_patch_size, self.merge_size);
        let (gh, gw) = (height / p, width / p);
        let patch_dim = 3 * t * p * p;
        // Rescale to [0, 1], then normalise, as `rescale_and_normalize` (in f32).
        let lut: Vec<[f32; 3]> =
            (0..=255u8).map(|v| std::array::from_fn(|c| (v as f32 * (1.0 / 255.0) - self.mean[c]) / self.std[c])).collect();
        let mut pixels = Vec::with_capacity(gh * gw * patch_dim);
        for (r, c) in patch_positions(gh, gw, m) {
            for ch in 0..3 {
                // Every temporal slice repeats the still image.
                for _ in 0..t {
                    for y in 0..p {
                        let row = (r * p + y) * width;
                        pixels.extend((0..p).map(|x| lut[img.data[(row + c * p + x) * 3 + ch] as usize][ch]));
                    }
                }
            }
        }
        let mut hasher = std::hash::DefaultHasher::new();
        (gh, gw).hash(&mut hasher);
        img.data.hash(&mut hasher);
        Ok(ImagePatches { pixels, grid_h: gh, grid_w: gw, merge: m, hash: hasher.finish() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn processor() -> ImageProcessor {
        ImageProcessor {
            patch_size: 2,
            temporal_patch_size: 2,
            merge_size: 2,
            min_pixels: 16,
            max_pixels: 256,
            mean: [0.5; 3],
            std: [0.5; 3],
        }
    }

    #[test]
    fn smart_resize_matches_transformers() {
        // Values computed with transformers' smart_resize (factor 32, Qwen3.5 limits).
        let (min, max) = (65_536, 16_777_216);
        assert_eq!(smart_resize(300, 200, 32, min, max).unwrap(), (320, 224));
        assert_eq!(smart_resize(1080, 1920, 32, min, max).unwrap(), (1088, 1920));
        assert_eq!(smart_resize(1080, 1920, 32, min, 512 * 512).unwrap(), (384, 672));
        assert_eq!(smart_resize(48, 80, 32, min, max).unwrap(), (224, 352));
        // Python rounds halves to even: 336 / 32 = 10.5 → 10.
        assert_eq!(smart_resize(336, 336, 32, 0, max).unwrap(), (320, 320));
        assert!(smart_resize(10, 3000, 32, min, max).is_err());
    }

    #[test]
    fn patches_follow_merge_windows_and_repeat_frames() {
        // 4×4 image, 2×2 patches → a 2×2 grid, one merge window.
        let data = (0..16u8).flat_map(|i| [i * 10, 0, 255]).collect();
        let img = RgbImage { width: 4, height: 4, data };
        let out = processor().preprocess(&img).unwrap();
        assert_eq!((out.grid_h, out.grid_w, out.tokens(), out.pixels.len()), (2, 2, 1, 4 * 24));
        let norm = |v: u8| (v as f32 * (1.0 / 255.0) - 0.5) / 0.5;
        // Patch 1 (top right) red channel, both frames: pixels 2, 3, 6, 7.
        let patch = &out.pixels[24..48];
        for frame in 0..2 {
            assert_eq!(&patch[frame * 4..frame * 4 + 4], &[norm(20), norm(30), norm(60), norm(70)]);
        }
        assert_eq!(patch[8], norm(0));
        assert_eq!(patch[16], norm(255));
        let mut other = img.clone();
        other.data[0] = 1;
        assert_ne!(processor().preprocess(&other).unwrap().hash, out.hash);
    }
}

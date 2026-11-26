//! Image flags of `trit generate`, `trit chat` and `trit serve`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use clap::Args;

use trit::image::{ImagePatches, ImageProcessor, DEFAULT_MAX_PIXELS};
use trit::inference::server::images::ImageLimits;
use trit::inference::{no_vision, IMAGE_PLACEHOLDER};
use trit::models::Transformer;
use trit::{Result, TritError};

#[derive(Args, Clone)]
pub struct ImageArgs {
    /// Image (PNG or JPEG) shown to a vision-language model before the
    /// prompt; repeat for several.
    #[arg(long = "image")]
    pub images: Vec<PathBuf>,
    /// Largest image area after resizing, in pixels (every 32 × 32 pixels
    /// become one token of prefill; the model's own limit applies too).
    #[arg(long, default_value_t = DEFAULT_MAX_PIXELS)]
    pub image_max_pixels: usize,
}

impl ImageArgs {
    /// The preprocessing of `model`'s vision tower with this cap.
    pub fn processor(&self, model: &Transformer) -> Result<ImageProcessor> {
        let vision = model.vision().ok_or_else(no_vision)?;
        Ok(vision.config().processor(Some(self.image_max_pixels)))
    }

    /// Load and preprocess the `--image` files (none needs no vision tower).
    pub fn load_all(&self, model: &Transformer) -> Result<Vec<Arc<ImagePatches>>> {
        self.images.iter().map(|p| self.load(model, p)).collect()
    }

    /// Load and preprocess one image file, reporting its size on stderr.
    pub fn load(&self, model: &Transformer, path: &Path) -> Result<Arc<ImagePatches>> {
        let bytes = std::fs::read(path).map_err(|e| TritError::config(format!("cannot read image {}: {e}", path.display())))?;
        let patches = self.processor(model)?.load(&bytes).map_err(|e| TritError::config(format!("{}: {e}", path.display())))?;
        let (rows, cols) = patches.merged_grid();
        eprintln!("image {}: {} tokens ({cols}×{rows} after resizing)", path.display(), patches.tokens());
        Ok(Arc::new(patches))
    }
}

/// Chat message content showing `images` images before `text`.
pub fn with_images(images: usize, text: &str) -> String {
    IMAGE_PLACEHOLDER.repeat(images) + text
}

/// Image limits of `trit serve`.
#[derive(Args, Clone)]
pub struct ServerImageArgs {
    /// Largest image area after resizing, in pixels (every 32 × 32 pixels
    /// become one token of prefill).
    #[arg(long, default_value_t = DEFAULT_MAX_PIXELS)]
    pub image_max_pixels: usize,
    /// Images per request (all messages of the conversation).
    #[arg(long, default_value_t = ImageLimits::default().max_images)]
    pub max_images: usize,
    /// Largest encoded image (PNG/JPEG bytes).
    #[arg(long, default_value_t = ImageLimits::default().max_bytes)]
    pub max_image_bytes: usize,
    /// Accept `image_url` parts naming local files (`file://…` or absolute
    /// paths); only for trusted clients on the same machine.
    #[arg(long)]
    pub allow_image_files: bool,
}

impl ServerImageArgs {
    pub fn limits(&self) -> ImageLimits {
        ImageLimits {
            max_images: self.max_images,
            max_bytes: self.max_image_bytes,
            max_pixels: self.image_max_pixels,
            allow_files: self.allow_image_files,
        }
    }
}

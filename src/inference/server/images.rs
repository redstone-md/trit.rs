//! Images in chat requests: OpenAI `image_url` content parts (data URLs,
//! optionally local files), their limits and their preprocessing.

use std::sync::Arc;

use serde_json::Value;

use crate::image::{ImagePatches, DEFAULT_MAX_PIXELS};
use crate::models::VisionConfig;
use crate::{bail, Result, TritError};

/// Where the bytes of an image of a request come from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImageRef {
    /// Decoded from a `data:image/…;base64,…` URL.
    Data(Vec<u8>),
    /// A local file (`file://…` or an absolute path), read only when the
    /// server allows it.
    File(String),
    /// An `http(s)` URL (not fetched).
    Remote(String),
}

/// Limits of the images of one request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageLimits {
    /// Images in the whole conversation.
    pub max_images: usize,
    /// Encoded size of one image.
    pub max_bytes: usize,
    /// Area every image is resized to at most (fewer tokens, faster prefill).
    pub max_pixels: usize,
    /// Accept local file paths (only for trusted clients on the same machine).
    pub allow_files: bool,
}

impl Default for ImageLimits {
    fn default() -> Self {
        Self { max_images: 8, max_bytes: 10 << 20, max_pixels: DEFAULT_MAX_PIXELS, allow_files: false }
    }
}

/// The image of an `image_url` (or Responses-style `input_image`) part:
/// `{"image_url": {"url": …}}` or `{"image_url": "…"}`.
pub fn parse_part(part: &Value) -> std::result::Result<ImageRef, String> {
    let url = match &part["image_url"] {
        Value::String(s) => s.as_str(),
        v => v["url"].as_str().ok_or("an image part has no 'image_url.url' string")?,
    };
    if let Some(rest) = url.strip_prefix("data:") {
        let (meta, data) = rest.split_once(',').ok_or("malformed data URL")?;
        let media = meta.strip_suffix(";base64").ok_or("data URLs of images must be base64-encoded")?;
        if !media.starts_with("image/") {
            return Err(format!("a data URL of type '{media}' is not an image"));
        }
        return base64_decode(data).map(ImageRef::Data).ok_or_else(|| "invalid base64 in a data URL".into());
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        return Ok(ImageRef::Remote(url.to_string()));
    }
    let path = url.strip_prefix("file://").unwrap_or(url);
    if path.starts_with('/') {
        return Ok(ImageRef::File(path.to_string()));
    }
    Err("image URLs must be data URLs (data:image/png;base64,…)".into())
}

/// Standard or URL-safe base64, padding and whitespace optional.
fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let value = |c: u8| match c {
        b'A'..=b'Z' => Some(c - b'A'),
        b'a'..=b'z' => Some(c - b'a' + 26),
        b'0'..=b'9' => Some(c - b'0' + 52),
        b'+' | b'-' => Some(62),
        b'/' | b'_' => Some(63),
        _ => None,
    };
    let digits: Vec<u8> = text.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
    let digits = digits.strip_suffix(b"==").or_else(|| digits.strip_suffix(b"=")).unwrap_or(&digits);
    if digits.len() % 4 == 1 {
        return None;
    }
    let mut out = Vec::with_capacity(digits.len() * 3 / 4);
    for chunk in digits.chunks(4) {
        let mut acc = 0u32;
        for &c in chunk {
            acc = acc << 6 | value(c)? as u32;
        }
        let bytes = acc << (6 * (4 - chunk.len()));
        out.extend_from_slice(&bytes.to_be_bytes()[1..chunk.len()]);
    }
    Some(out)
}

/// Read, check and preprocess the images of a request for `vision`.
pub fn load(refs: &[ImageRef], limits: &ImageLimits, vision: &VisionConfig) -> Result<Vec<Arc<ImagePatches>>> {
    if refs.len() > limits.max_images {
        bail!(Config, "the request has {} images, more than the limit of {}", refs.len(), limits.max_images);
    }
    let processor = vision.processor(Some(limits.max_pixels));
    refs.iter()
        .enumerate()
        .map(|(i, r)| {
            let fail = |e: String| TritError::config(format!("image {}: {e}", i + 1));
            let bytes = match r {
                ImageRef::Data(bytes) => bytes.clone(),
                ImageRef::File(path) if limits.allow_files => std::fs::read(path).map_err(|e| fail(format!("cannot read {path}: {e}")))?,
                ImageRef::File(_) => return Err(fail("local image files are not enabled on this server (--allow-image-files)".into())),
                ImageRef::Remote(url) => {
                    return Err(fail(format!(
                        "remote image URLs ({url}) are not fetched; send the image as a data URL (data:image/png;base64,…)"
                    )))
                }
            };
            if bytes.len() > limits.max_bytes {
                return Err(fail(format!("{} bytes exceed the limit of {}", bytes.len(), limits.max_bytes)));
            }
            processor.load(&bytes).map(Arc::new).map_err(|e| fail(e.to_string()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn base64_variants() {
        assert_eq!(base64_decode("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64_decode("aGVsbG8").unwrap(), b"hello");
        assert_eq!(base64_decode("aGVs\nbG8h").unwrap(), b"hell\x6f!");
        assert_eq!(base64_decode("_-8=").unwrap(), [0xFF, 0xEF]);
        assert_eq!(base64_decode("").unwrap(), b"");
        assert!(base64_decode("a").is_none());
        assert!(base64_decode("ab$=").is_none());
    }

    #[test]
    fn image_parts() {
        let data = json!({ "type": "image_url", "image_url": { "url": "data:image/png;base64,iVBO" } });
        assert_eq!(parse_part(&data).unwrap(), ImageRef::Data(vec![0x89, 0x50, 0x4E]));
        let short = json!({ "type": "input_image", "image_url": "https://example.com/a.png" });
        assert_eq!(parse_part(&short).unwrap(), ImageRef::Remote("https://example.com/a.png".into()));
        let file = json!({ "type": "image_url", "image_url": { "url": "file:///tmp/a.png" } });
        assert_eq!(parse_part(&file).unwrap(), ImageRef::File("/tmp/a.png".into()));
        for bad in [
            json!({ "type": "image_url", "image_url": {} }),
            json!({ "type": "image_url", "image_url": { "url": "data:text/plain;base64,aGk=" } }),
            json!({ "type": "image_url", "image_url": { "url": "data:image/png,raw" } }),
            json!({ "type": "image_url", "image_url": { "url": "a.png" } }),
        ] {
            assert!(parse_part(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn limits_are_enforced() {
        let v: VisionConfig = serde_json::from_value(json!({
            "depth": 1, "hidden_size": 8, "intermediate_size": 8, "num_heads": 2, "in_channels": 3, "patch_size": 2,
            "temporal_patch_size": 2, "spatial_merge_size": 2, "out_hidden_size": 8, "num_position_embeddings": 4,
            "image_token_id": 1, "vision_start_token_id": 2, "vision_end_token_id": 3
        }))
        .unwrap();
        let limits = ImageLimits { max_images: 1, max_bytes: 4, ..Default::default() };
        let err = |refs: &[ImageRef]| load(refs, &limits, &v).unwrap_err().to_string();
        assert!(err(&[ImageRef::Data(vec![0; 3]), ImageRef::Data(vec![0; 3])]).contains("limit of 1"));
        assert!(err(&[ImageRef::Data(vec![0; 5])]).contains("exceed"));
        assert!(err(&[ImageRef::File("/etc/passwd".into())]).contains("not enabled"));
        assert!(err(&[ImageRef::Remote("http://x/y.png".into())]).contains("data URL"));
        assert!(err(&[ImageRef::Data(vec![1, 2, 3])]).contains("unsupported image format"));
    }
}

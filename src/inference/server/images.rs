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
    let path = url.strip_prefix("file://").map_or(url, file_url_path);
    if std::path::Path::new(path).has_root() {
        return Ok(ImageRef::File(path.to_string()));
    }
    Err("image URLs must be data URLs (data:image/png;base64,…)".into())
}

/// Local path of a `file://` URL without its scheme. On Windows the path of
/// `file:///C:/dir/a.png` is `C:/dir/a.png` (RFC 8089, appendix E.2), not the
/// root-relative `/C:/dir/a.png`.
fn file_url_path(rest: &str) -> &str {
    match rest.as_bytes() {
        [b'/', drive, b':', ..] if cfg!(windows) && drive.is_ascii_alphabetic() => &rest[1..],
        _ => rest,
    }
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

fn too_big(len: impl std::fmt::Display, max_bytes: usize) -> String {
    format!("{len} bytes exceed the limit of {max_bytes}")
}

/// The bytes of a regular file of at most `max_bytes`, never reading more:
/// devices (`/dev/zero`), FIFOs and directories are refused before opening.
fn read_file(path: &str, max_bytes: usize) -> std::result::Result<Vec<u8>, String> {
    use std::io::Read;
    let cannot = |e: std::io::Error| format!("cannot read {path}: {e}");
    let check = |meta: std::fs::Metadata| {
        if !meta.is_file() {
            return Err(format!("{path} is not a regular file"));
        }
        if meta.len() > max_bytes as u64 {
            return Err(too_big(meta.len(), max_bytes));
        }
        Ok(())
    };
    check(std::fs::metadata(path).map_err(cannot)?)?;
    let file = std::fs::File::open(path).map_err(cannot)?;
    // Again on the open file, in case the path was swapped in between.
    check(file.metadata().map_err(cannot)?)?;
    let mut bytes = Vec::new();
    file.take(max_bytes as u64 + 1).read_to_end(&mut bytes).map_err(cannot)?;
    Ok(bytes)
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
                ImageRef::File(path) if limits.allow_files => read_file(path, limits.max_bytes).map_err(fail)?,
                ImageRef::File(_) => return Err(fail("local image files are not enabled on this server (--allow-image-files)".into())),
                ImageRef::Remote(url) => {
                    return Err(fail(format!(
                        "remote image URLs ({url}) are not fetched; send the image as a data URL (data:image/png;base64,…)"
                    )))
                }
            };
            if bytes.len() > limits.max_bytes {
                return Err(fail(too_big(bytes.len(), limits.max_bytes)));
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
        // Drive-letter paths, as URLs and as plain absolute paths, on Windows.
        let drive = json!({ "type": "image_url", "image_url": { "url": "file:///C:/img/a.png" } });
        let want = if cfg!(windows) { "C:/img/a.png" } else { "/C:/img/a.png" };
        assert_eq!(parse_part(&drive).unwrap(), ImageRef::File(want.into()));
        let plain = parse_part(&json!({ "type": "image_url", "image_url": r"C:\img\a.png" }));
        assert_eq!(plain.ok(), cfg!(windows).then(|| ImageRef::File(r"C:\img\a.png".into())));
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

    #[test]
    fn local_files_are_bounded_and_regular() {
        let dir = std::env::temp_dir().join(format!("trit-image-files-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (small, big) = (dir.join("small.bin"), dir.join("big.bin"));
        std::fs::write(&small, [1, 2, 3]).unwrap();
        std::fs::write(&big, [0; 5]).unwrap();
        let path = |p: &std::path::Path| p.to_str().unwrap().to_string();
        assert_eq!(read_file(&path(&small), 4).unwrap(), [1, 2, 3]);
        assert!(read_file(&path(&big), 4).unwrap_err().contains("exceed"));
        assert!(read_file(&path(&dir), 4).unwrap_err().contains("not a regular file"));
        assert!(read_file(&path(&dir.join("missing")), 4).unwrap_err().contains("cannot read"));
        // Devices are refused without reading them (this would never end).
        if std::path::Path::new("/dev/zero").exists() {
            assert!(read_file("/dev/zero", 4).unwrap_err().contains("not a regular file"));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

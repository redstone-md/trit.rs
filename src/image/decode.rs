//! PNG and JPEG decoding to 8-bit RGB, converted the way `transformers`
//! prepares images (`convert_to_rgb`): grayscale is replicated, palettes are
//! expanded, transparency is composited onto white exactly as Pillow's
//! `alpha_composite` does. JPEG EXIF orientation is applied (as Pillow's
//! `ImageOps.exif_transpose`).

use std::io::Cursor;

use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

use super::RgbImage;
use crate::{bail, Result, TritError};

const PNG_MAGIC: &[u8] = b"\x89PNG\r\n\x1a\n";
const JPEG_MAGIC: &[u8] = &[0xFF, 0xD8, 0xFF];

/// Decode a PNG or JPEG file whose width × height is at most `max_pixels`.
pub fn decode(bytes: &[u8], max_pixels: usize) -> Result<RgbImage> {
    let image = if bytes.starts_with(PNG_MAGIC) {
        decode_png(bytes, max_pixels)?
    } else if bytes.starts_with(JPEG_MAGIC) {
        decode_jpeg(bytes, max_pixels)?
    } else {
        bail!(Config, "unsupported image format (PNG and JPEG are supported)");
    };
    if image.width == 0 || image.height == 0 {
        bail!(Config, "the image is empty");
    }
    Ok(image)
}

fn check_size(width: usize, height: usize, max_pixels: usize) -> Result<()> {
    if width.saturating_mul(height) > max_pixels {
        bail!(Config, "the image is {width}×{height} pixels, more than the limit of {max_pixels}");
    }
    Ok(())
}

fn decode_png(bytes: &[u8], max_pixels: usize) -> Result<RgbImage> {
    let bad = |e: png::DecodingError| TritError::config(format!("invalid PNG: {e}"));
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let header = decoder.read_header_info().map_err(bad)?;
    check_size(header.width as usize, header.height as usize, max_pixels)?;
    let mut reader = decoder.read_info().map_err(bad)?;
    let mut buf = vec![0; reader.output_buffer_size().ok_or_else(|| TritError::config("the PNG image is too large"))?];
    let frame = reader.next_frame(&mut buf).map_err(bad)?;
    buf.truncate(frame.buffer_size());
    let (width, height) = (frame.width as usize, frame.height as usize);
    let channels = match frame.color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Indexed => bail!(Config, "unexpected indexed PNG output"),
    };
    // Rows may be padded beyond `width · channels` bytes.
    let line = frame.line_size;
    let pixels = (0..height).flat_map(|y| buf[y * line..y * line + width * channels].chunks_exact(channels));
    Ok(RgbImage { width, height, data: pixels.flat_map(to_rgb).collect() })
}

/// One pixel of 1 to 4 channels (gray, gray + alpha, RGB, RGBA) as RGB.
fn to_rgb(px: &[u8]) -> [u8; 3] {
    match *px {
        [g] => [g; 3],
        [g, a] => [over_white(g, a); 3],
        [r, g, b] => [r, g, b],
        [r, g, b, a] => [over_white(r, a), over_white(g, a), over_white(b, a)],
        _ => unreachable!("1 to 4 channels"),
    }
}

/// `value` with opacity `alpha` composited onto white, rounded like Pillow's
/// `alpha_composite` (7-bit fixed point, `÷ 255` by shifts).
fn over_white(value: u8, alpha: u8) -> u8 {
    const BITS: u32 = 7;
    if alpha == 0 {
        return 255;
    }
    let (v, a) = (value as u32, alpha as u32);
    let coef1 = a * 255 * 255 * (1 << BITS) / (255 * 255);
    let coef2 = 255 * (1 << BITS) - coef1;
    let tmp = v * coef1 + 255 * coef2 + (0x80 << BITS);
    ((((tmp >> 8) + tmp) >> 8) >> BITS) as u8
}

fn decode_jpeg(bytes: &[u8], max_pixels: usize) -> Result<RgbImage> {
    let bad = |e: zune_jpeg::errors::DecodeErrors| TritError::config(format!("invalid JPEG: {e:?}"));
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    decoder.decode_headers().map_err(bad)?;
    let info = decoder.info().ok_or_else(|| TritError::config("invalid JPEG: no image header"))?;
    let (width, height) = (info.width as usize, info.height as usize);
    check_size(width, height, max_pixels)?;
    let orientation = decoder.exif().and_then(|e| exif_orientation(e)).unwrap_or(1);
    let data = decoder.decode().map_err(bad)?;
    if data.len() != width * height * 3 {
        bail!(Config, "invalid JPEG: decoded {} bytes for {width}×{height} RGB", data.len());
    }
    Ok(orient(RgbImage { width, height, data }, orientation))
}

/// The orientation tag (0x0112) of IFD0 in EXIF data starting at its TIFF header.
fn exif_orientation(exif: &[u8]) -> Option<u16> {
    let exif = exif.strip_prefix(b"Exif\0\0").unwrap_or(exif);
    let little = match exif.get(..2)? {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let u16_at = |at: usize| -> Option<u16> {
        let b: [u8; 2] = exif.get(at..at + 2)?.try_into().ok()?;
        Some(if little { u16::from_le_bytes(b) } else { u16::from_be_bytes(b) })
    };
    let u32_at = |at: usize| -> Option<u32> {
        let b: [u8; 4] = exif.get(at..at + 4)?.try_into().ok()?;
        Some(if little { u32::from_le_bytes(b) } else { u32::from_be_bytes(b) })
    };
    let ifd = u32_at(4)? as usize;
    (0..u16_at(ifd)? as usize).map(|i| ifd + 2 + 12 * i).find(|&e| u16_at(e) == Some(0x0112)).and_then(|e| u16_at(e + 8))
}

/// Apply an EXIF orientation (1–8) so the image is shown upright.
fn orient(img: RgbImage, orientation: u16) -> RgbImage {
    let (w, h) = (img.width, img.height);
    if !(2..=8).contains(&orientation) {
        return img;
    }
    // Orientations 5 to 8 swap the axes.
    let (ow, oh) = if orientation >= 5 { (h, w) } else { (w, h) };
    // Source pixel of output pixel (row, column).
    let src = |r: usize, c: usize| match orientation {
        2 => (r, w - 1 - c),
        3 => (h - 1 - r, w - 1 - c),
        4 => (h - 1 - r, c),
        5 => (c, r),
        6 => (h - 1 - c, r),
        7 => (h - 1 - c, w - 1 - r),
        _ => (c, w - 1 - r),
    };
    let mut data = Vec::with_capacity(img.data.len());
    for r in 0..oh {
        for c in 0..ow {
            let (sr, sc) = src(r, c);
            data.extend_from_slice(&img.data[(sr * w + sc) * 3..(sr * w + sc + 1) * 3]);
        }
    }
    RgbImage { width: ow, height: oh, data }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_png(width: u32, height: u32, color: png::ColorType, pixels: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut enc = png::Encoder::new(&mut out, width, height);
        enc.set_color(color);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header().unwrap().write_image_data(pixels).unwrap();
        out
    }

    #[test]
    fn png_color_types_become_rgb() {
        let rgb = decode(&encode_png(2, 1, png::ColorType::Rgb, &[1, 2, 3, 4, 5, 6]), 100).unwrap();
        assert_eq!((rgb.width, rgb.height, rgb.data), (2, 1, vec![1, 2, 3, 4, 5, 6]));
        let gray = decode(&encode_png(1, 2, png::ColorType::Grayscale, &[9, 200]), 100).unwrap();
        assert_eq!(gray.data, vec![9, 9, 9, 200, 200, 200]);
        // Transparent pixels turn white, opaque ones keep their colour.
        let rgba = decode(&encode_png(3, 1, png::ColorType::Rgba, &[10, 20, 30, 0, 10, 20, 30, 255, 0, 0, 0, 128]), 100).unwrap();
        assert_eq!(&rgba.data[..6], &[255, 255, 255, 10, 20, 30]);
        // Pillow: black at alpha 128 over white is 127.
        assert_eq!(&rgba.data[6..], &[127, 127, 127]);
        assert!(decode(&encode_png(20, 20, png::ColorType::Rgb, &[0; 1200]), 100).is_err());
        assert!(decode(b"GIF89a....", 100).is_err());
    }

    #[test]
    fn alpha_composite_matches_pillow() {
        // Values from PIL.Image.alpha_composite(white, (v, v, v, a)).
        for (v, a, want) in [(0, 255, 0), (200, 255, 200), (0, 1, 254), (100, 50, 225), (37, 200, 84), (255, 3, 255)] {
            assert_eq!(over_white(v, a), want, "v={v} a={a}");
        }
    }

    #[test]
    fn exif_orientations_rotate_and_mirror() {
        // 3×2 image with distinct pixels 0..6 (red channel).
        let img = RgbImage { width: 3, height: 2, data: (0..6u8).flat_map(|v| [v, 0, 0]).collect() };
        let red = |i: &RgbImage| i.data.chunks(3).map(|p| p[0]).collect::<Vec<_>>();
        assert_eq!(red(&orient(img.clone(), 1)), [0, 1, 2, 3, 4, 5]);
        assert_eq!(red(&orient(img.clone(), 2)), [2, 1, 0, 5, 4, 3]);
        assert_eq!(red(&orient(img.clone(), 3)), [5, 4, 3, 2, 1, 0]);
        // Rotate 90° clockwise: 2 columns, 3 rows.
        let cw = orient(img.clone(), 6);
        assert_eq!((cw.width, cw.height, red(&cw)), (2, 3, vec![3, 0, 4, 1, 5, 2]));
        assert_eq!(red(&orient(img.clone(), 8)), [2, 5, 1, 4, 0, 3]);
        assert_eq!(red(&orient(img.clone(), 5)), [0, 3, 1, 4, 2, 5]);
        assert_eq!(red(&orient(img, 7)), [5, 2, 4, 1, 3, 0]);
        let tiff = [b'M', b'M', 0, 42, 0, 0, 0, 8, 0, 1, 0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0];
        assert_eq!(exif_orientation(&tiff), Some(6));
    }
}

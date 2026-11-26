//! Bicubic resampling that reproduces Pillow's `Image.resize(size,
//! Image.BICUBIC)` bit for bit: a separable convolution whose kernel
//! (Keys, `a = -0.5`) is stretched by the scale factor when shrinking
//! (antialiasing), with 22-bit fixed-point weights and an 8-bit intermediate
//! image between the horizontal and the vertical pass (`libImaging/Resample.c`).

use super::RgbImage;

/// Fractional bits of the fixed-point weights (`32 - 8 - 2` in Pillow).
const PRECISION_BITS: u32 = 22;
/// Half-width of the bicubic kernel in source pixels (before stretching).
const SUPPORT: f64 = 2.0;
const CHANNELS: usize = 3;

/// Keys' cubic convolution kernel with `a = -0.5`.
fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Taps of every output pixel along one axis: first source index and fixed-point weights.
struct Taps {
    start: Vec<usize>,
    weights: Vec<Vec<i32>>,
}

impl Taps {
    /// Weights of `out` pixels sampled from `inp` (Pillow's `precompute_coeffs`
    /// and `normalize_coeffs_8bpc`).
    fn new(inp: usize, out: usize) -> Self {
        let scale = inp as f64 / out as f64;
        let filter_scale = scale.max(1.0);
        let (support, inv_scale) = (SUPPORT * filter_scale, 1.0 / filter_scale);
        let (mut start, mut weights) = (Vec::with_capacity(out), Vec::with_capacity(out));
        for x in 0..out {
            let center = (x as f64 + 0.5) * scale;
            // `(int)` in C truncates towards zero.
            let lo = ((center - support + 0.5) as i64).max(0) as usize;
            let hi = ((center + support + 0.5) as i64).min(inp as i64) as usize;
            let w: Vec<f64> = (lo..hi).map(|i| bicubic((i as f64 - center + 0.5) * inv_scale)).collect();
            let total: f64 = w.iter().sum();
            let fixed = w
                .iter()
                .map(|&v| {
                    let v = if total != 0.0 { v / total } else { v };
                    let scaled = v * (1u32 << PRECISION_BITS) as f64;
                    (if v < 0.0 { scaled - 0.5 } else { scaled + 0.5 }) as i32
                })
                .collect();
            start.push(lo);
            weights.push(fixed);
        }
        Self { start, weights }
    }
}

/// Round a fixed-point sum to a byte (Pillow's `clip8`, with its rounding bias added first).
#[inline]
fn clip8(sum: i32) -> u8 {
    if sum >= (1 << PRECISION_BITS) << 8 {
        255
    } else if sum <= 0 {
        0
    } else {
        (sum >> PRECISION_BITS) as u8
    }
}

/// Resample rows `rows` of `src` horizontally to `width` columns.
fn horizontal(src: &RgbImage, rows: std::ops::Range<usize>, width: usize) -> RgbImage {
    let taps = Taps::new(src.width, width);
    let mut data = vec![0u8; rows.len() * width * CHANNELS];
    for (y, out) in rows.zip(data.chunks_mut(width * CHANNELS)) {
        let row = &src.data[y * src.width * CHANNELS..(y + 1) * src.width * CHANNELS];
        for (x, px) in out.chunks_mut(CHANNELS).enumerate() {
            for (c, v) in px.iter_mut().enumerate() {
                let mut sum = 1 << (PRECISION_BITS - 1);
                for (i, &w) in taps.weights[x].iter().enumerate() {
                    sum += row[(taps.start[x] + i) * CHANNELS + c] as i32 * w;
                }
                *v = clip8(sum);
            }
        }
    }
    RgbImage { width, height: data.len() / (width * CHANNELS), data }
}

/// Resample `src` vertically to `height` rows, `first` being the source row of `src`'s top.
fn vertical(src: &RgbImage, taps: &Taps, first: usize, height: usize) -> RgbImage {
    let stride = src.width * CHANNELS;
    let mut data = vec![0u8; height * stride];
    for (y, out) in data.chunks_mut(stride).enumerate() {
        for (i, v) in out.iter_mut().enumerate() {
            let mut sum = 1 << (PRECISION_BITS - 1);
            for (k, &w) in taps.weights[y].iter().enumerate() {
                sum += src.data[(taps.start[y] - first + k) * stride + i] as i32 * w;
            }
            *v = clip8(sum);
        }
    }
    RgbImage { width: src.width, height, data }
}

/// `img` resized to `width × height` like Pillow's bicubic `resize`.
pub fn resize_bicubic(img: &RgbImage, width: usize, height: usize) -> RgbImage {
    if (width, height) == (img.width, img.height) {
        return img.clone();
    }
    let vert = Taps::new(img.height, height);
    // Only the source rows the vertical pass reads go through the horizontal one.
    let first = vert.start[0];
    let last = vert.start[height - 1] + vert.weights[height - 1].len();
    let (tmp, first) = if width != img.width { (horizontal(img, first..last, width), first) } else { (img.clone(), 0) };
    if height != img.height {
        vertical(&tmp, &vert, first, height)
    } else {
        tmp
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(width: usize, height: usize) -> RgbImage {
        let data =
            (0..height).flat_map(|y| (0..width).flat_map(move |x| [(x * 255 / width) as u8, (y * 255 / height) as u8, 128])).collect();
        RgbImage { width, height, data }
    }

    #[test]
    fn weights_sum_to_one_and_constant_images_stay_constant() {
        for (inp, out) in [(10, 3), (3, 10), (7, 7), (100, 33)] {
            let taps = Taps::new(inp, out);
            for w in &taps.weights {
                let sum: i64 = w.iter().map(|&v| v as i64).sum();
                assert!((sum - (1 << PRECISION_BITS)).abs() <= w.len() as i64, "{inp}→{out}: {sum}");
            }
        }
        let flat = RgbImage { width: 9, height: 5, data: vec![77; 9 * 5 * 3] };
        let out = resize_bicubic(&flat, 4, 13);
        assert_eq!((out.width, out.height), (4, 13));
        assert!(out.data.iter().all(|&v| v == 77));
    }

    #[test]
    fn same_size_is_a_copy_and_shapes_follow_the_request() {
        let img = gradient(16, 8);
        assert_eq!(resize_bicubic(&img, 16, 8).data, img.data);
        let up = resize_bicubic(&img, 32, 20);
        assert_eq!((up.width, up.height, up.data.len()), (32, 20, 32 * 20 * 3));
        // Monotone gradients stay (nearly) monotone along their axis.
        let row: Vec<u8> = (0..32).map(|x| up.data[(10 * 32 + x) * 3]).collect();
        assert!(row.windows(2).all(|w| w[1] + 2 >= w[0]), "{row:?}");
    }
}

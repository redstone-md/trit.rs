//! Row dequantisation of the legacy, K-quant and ternary GGUF encodings.

use super::tensor::{codebook_of, type_name, type_spec, I2_S};
use crate::dtype::Half;
use crate::quant::NONLINEAR_LEVELS;
use crate::{bail, Result};

#[inline]
fn h16(bytes: &[u8]) -> f32 {
    crate::dtype::f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// Dequantise one contiguous row of a supported GGUF tensor type: `row` must
/// hold exactly the blocks that encode `out.len()` values.
pub fn dequantize_row(ty: u32, row: &[u8], out: &mut [f32]) -> Result<()> {
    let Some((block, block_bytes, name)) = type_spec(ty) else {
        bail!(Format, "GGUF type {ty} ({}) is not supported", type_name(ty));
    };
    if !out.len().is_multiple_of(block) || row.len() != out.len() / block * block_bytes {
        bail!(Shape, "a {name} row of {} bytes does not encode {} values", row.len(), out.len());
    }
    if let Some(codebook) = codebook_of(ty) {
        codebook.dequantize(row, out);
        return Ok(());
    }
    match ty {
        0 => {
            for (o, &b) in out.iter_mut().zip(row.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(b);
            }
        }
        1 | 30 => {
            let half = if ty == 1 { Half::F16 } else { Half::BF16 };
            for (o, &b) in out.iter_mut().zip(row.as_chunks::<2>().0) {
                *o = half.decode(u16::from_le_bytes(b));
            }
        }
        2 | 3 | 6 | 7 | 8 | 9 | 20 => dequantize_legacy(ty, row, out),
        10 | 11 | 12 | 13 | 14 | 34 | 35 => {
            for (rb, ob) in row.chunks_exact(block_bytes).zip(out.as_chunks_mut::<256>().0) {
                dequantize_superblock(ty, rb, ob);
            }
        }
        I2_S => bail!(Format, "an {name} row has no scale of its own"),
        41 => {
            for (rb, ob) in row.chunks_exact(block_bytes).zip(out.chunks_exact_mut(block)) {
                let d = h16(rb);
                ob.iter_mut().enumerate().for_each(|(i, o)| *o = if rb[2 + i / 8] >> (i % 8) & 1 == 1 { d } else { -d });
            }
        }
        42 | 142 => {
            for (rb, ob) in row.chunks_exact(block_bytes).zip(out.chunks_exact_mut(block)) {
                let d = h16(rb);
                ob.iter_mut().enumerate().for_each(|(i, o)| *o = (i32::from(rb[2 + i / 4] >> (2 * (i % 4)) & 3) - 1) as f32 * d);
            }
        }
        143 => {
            for (rb, ob) in row.chunks_exact(block_bytes).zip(out.chunks_exact_mut(block)) {
                dequantize_trits([(&rb[..16], 5), (&rb[16..24], 5), (&rb[24..26], 4)], h16(&rb[26..]), ob);
            }
        }
        _ => unreachable!("type_spec covers the supported types"),
    }
    Ok(())
}

/// The scale of a whole [`I2_S`] matrix, which follows its `codes` bytes of
/// 2-bit codes. Its rows are read with [`dequantize_i2_s`].
pub(super) fn i2_s_scale(bytes: &[u8], codes: usize) -> Result<f32> {
    let scale = f32::from_le_bytes(bytes[codes..codes + 4].try_into().expect("4 bytes"));
    if !scale.is_finite() {
        bail!(Format, "i2_s scale {scale} is not finite");
    }
    if bytes[..codes].iter().any(|b| b & (b >> 1) & 0x55 != 0) {
        bail!(Format, "i2_s codes must be 0, 1 or 2");
    }
    Ok(scale)
}

/// Dequantise one row of an [`I2_S`] matrix. Each byte of a block of 32
/// holds four values 32 apart, the first in its high bits.
pub(super) fn dequantize_i2_s(row: &[u8], scale: f32, out: &mut [f32]) {
    for (rb, ob) in row.as_chunks::<32>().0.iter().zip(out.as_chunks_mut::<128>().0) {
        ob.iter_mut().enumerate().for_each(|(i, o)| *o = (i32::from(rb[i % 32] >> (6 - i / 32 * 2) & 3) - 1) as f32 * scale);
    }
}

/// Dequantise one 256-value superblock of a K-quant or ternary type.
fn dequantize_superblock(ty: u32, row: &[u8], out: &mut [f32; 256]) {
    match ty {
        10 => dequantize_q2_k(row, out),
        11 => dequantize_q3_k(row, out),
        12 | 13 => dequantize_q45_k(ty, row, out),
        14 => dequantize_q6_k(row, out),
        34 => dequantize_tq1(row, out),
        35 => dequantize_tq2(row, out),
        _ => unreachable!(),
    }
}

/// Dequantise the 32-value blocks of a legacy (or iq4_nl) type.
fn dequantize_legacy(ty: u32, row: &[u8], out: &mut [f32]) {
    let block_size = type_spec(ty).expect("legacy type").1;
    for (b, chunk) in row.chunks_exact(block_size).zip(out.as_chunks_mut::<32>().0) {
        match ty {
            2 | 3 | 6 | 7 => {
                let d = h16(&b[0..2]);
                let min = if ty == 3 || ty == 7 { h16(&b[2..4]) } else { 0.0 };
                let base = if ty == 3 || ty == 7 { 4 } else { 2 };
                let (qh, qs) = if ty == 6 || ty == 7 {
                    (Some(u32::from_le_bytes(b[base..base + 4].try_into().expect("qh"))), &b[base + 4..base + 20])
                } else {
                    (None, &b[base..base + 16])
                };
                for j in 0..16 {
                    let (mut x0, mut x1) = ((qs[j] & 0xF) as i32, (qs[j] >> 4) as i32);
                    if let Some(h) = qh {
                        x0 |= (((h >> j) << 4) & 0x10) as i32;
                        x1 |= ((h >> (j + 12)) & 0x10) as i32;
                    }
                    let signed = ty == 2 || ty == 6;
                    let (v0, v1) = if signed {
                        ((x0 - 8 - 8 * i32::from(ty == 6)) as f32 * d, (x1 - 8 - 8 * i32::from(ty == 6)) as f32 * d)
                    } else {
                        (x0 as f32 * d + min, x1 as f32 * d + min)
                    };
                    chunk[j] = v0;
                    chunk[j + 16] = v1;
                }
            }
            8 | 9 => {
                let d = h16(&b[0..2]);
                let qs = if ty == 8 { &b[2..34] } else { &b[4..36] };
                for (o, &q) in chunk.iter_mut().zip(qs) {
                    *o = (q as i8) as f32 * d;
                }
            }
            // Importance-matrix 4-bit non-linear (mixed-quant files use it for
            // down-projections): 4-bit indices into a fixed table, fp16 scale.
            20 => {
                let d = h16(&b[0..2]);
                let qs = &b[2..18];
                for j in 0..16 {
                    chunk[j] = d * f32::from(NONLINEAR_LEVELS[(qs[j] & 0xF) as usize]);
                    chunk[j + 16] = d * f32::from(NONLINEAR_LEVELS[(qs[j] >> 4) as usize]);
                }
            }
            _ => unreachable!(),
        }
    }
}

fn dequantize_q2_k(row: &[u8], out: &mut [f32; 256]) {
    let scales = &row[..16];
    let qs = &row[16..80];
    let d = h16(&row[80..82]);
    let min = h16(&row[82..84]);
    let mut is = 0;
    let mut pos = 0;
    for q in qs.as_chunks::<32>().0 {
        let mut shift = 0;
        for _ in 0..4 {
            let sc = scales[is];
            is += 1;
            let (dl, ml) = (d * (sc & 0xF) as f32, min * (sc >> 4) as f32);
            for &v in &q[..16] {
                out[pos] = dl * ((v >> shift) & 3) as f32 - ml;
                pos += 1;
            }
            let sc = scales[is];
            is += 1;
            let (dl, ml) = (d * (sc & 0xF) as f32, min * (sc >> 4) as f32);
            for &v in &q[16..32] {
                out[pos] = dl * ((v >> shift) & 3) as f32 - ml;
                pos += 1;
            }
            shift += 2;
        }
    }
}

fn dequantize_q3_k(row: &[u8], out: &mut [f32; 256]) {
    let hm = &row[..32];
    let qbase = &row[32..96];
    let packed = &row[96..108];
    let d_all = h16(&row[108..110]);
    let kmask1 = 0x0303_0303u32;
    let kmask2 = 0x0f0f_0f0fu32;
    let mut aux = [0u32; 4];
    for i in 0..3 {
        aux[i] = u32::from_le_bytes(packed[i * 4..i * 4 + 4].try_into().expect("4 bytes"));
    }
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | ((tmp & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    let scales: Vec<i8> = aux.iter().flat_map(|x| x.to_le_bytes()).map(|b| b as i8).collect();
    let mut is = 0;
    let mut m = 1u8;
    let mut pos = 0;
    for q in qbase.as_chunks::<32>().0 {
        let mut shift = 0;
        for _ in 0..4 {
            for half in [0usize, 16] {
                let dl = d_all * (scales[is] as f32 - 32.0);
                is += 1;
                for l in 0..16 {
                    let high = if hm[l + half] & m != 0 { 0 } else { 4 };
                    out[pos] = dl * (((q[l + half] >> shift) & 3) as i32 - high) as f32;
                    pos += 1;
                }
            }
            shift += 2;
            m = m.wrapping_shl(1);
        }
    }
}

fn dequantize_q45_k(ty: u32, row: &[u8], out: &mut [f32; 256]) {
    let d = h16(&row[0..2]);
    let min = h16(&row[2..4]);
    let scales = &row[4..16];
    let (qs, qh) = if ty == 12 { (&row[16..144], None) } else { (&row[48..176], Some(&row[16..48])) };
    let mut is = 0;
    let mut pos = 0;
    let (mut u1, mut u2) = (1u8, 2u8);
    for q in qs.as_chunks::<32>().0 {
        let (sc, m) = get_scale_min_k4(is, scales);
        let (d1, m1) = (d * sc as f32, min * m as f32);
        let (sc, m) = get_scale_min_k4(is + 1, scales);
        let (d2, m2) = (d * sc as f32, min * m as f32);
        for l in 0..32 {
            let hi = qh.is_some_and(|h| h[l] & u1 != 0) as i32 * 16;
            out[pos] = d1 * ((q[l] & 0xF) as i32 + hi) as f32 - m1;
            pos += 1;
        }
        for l in 0..32 {
            let hi = qh.is_some_and(|h| h[l] & u2 != 0) as i32 * 16;
            out[pos] = d2 * ((q[l] >> 4) as i32 + hi) as f32 - m2;
            pos += 1;
        }
        is += 2;
        u1 = u1.wrapping_shl(2);
        u2 = u2.wrapping_shl(2);
    }
}

fn dequantize_q6_k(row: &[u8], out: &mut [f32; 256]) {
    let d = h16(&row[208..210]);
    let scales = &row[192..208];
    let mut pos = 0;
    for half in 0..2 {
        let ql = &row[half * 64..half * 64 + 64];
        let qh = &row[128 + half * 32..128 + half * 32 + 32];
        let sc = &scales[half * 8..half * 8 + 8];
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i8 as i32 - 32;
            let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 as i32 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 as i32 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 as i32 - 32;
            out[pos + l] = d * (sc[is] as i8) as f32 * q1 as f32;
            out[pos + l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
            out[pos + l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
            out[pos + l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
        }
        pos += 128;
    }
}

fn dequantize_tq2(row: &[u8], out: &mut [f32; 256]) {
    let d = h16(&row[64..66]);
    let mut pos = 0;
    for q in row[..64].as_chunks::<32>().0 {
        for shift in [0, 2, 4, 6] {
            for &b in q {
                out[pos] = ((((b >> shift) & 3) as i32) - 1) as f32 * d;
                pos += 1;
            }
        }
    }
}

fn dequantize_tq1(row: &[u8], out: &mut [f32; 256]) {
    dequantize_trits([(&row[..32], 5), (&row[32..48], 5), (&row[48..52], 4)], h16(&row[52..54]), out);
}

/// Base-3 digits of ggml's `TQ1_0`, scaled by `d`: each part holds a number
/// of digits per byte, the first digit of all its bytes first.
fn dequantize_trits(parts: [(&[u8], usize); 3], d: f32, out: &mut [f32]) {
    let digits =
        parts.iter().flat_map(|&(bytes, n)| [1u8, 3, 9, 27, 81][..n].iter().flat_map(move |&p| bytes.iter().map(move |&b| (b, p))));
    for (o, (b, p)) in out.iter_mut().zip(digits) {
        let digit = (u16::from(b.wrapping_mul(p)) * 3) >> 8;
        *o = (i32::from(digit) - 1) as f32 * d;
    }
}

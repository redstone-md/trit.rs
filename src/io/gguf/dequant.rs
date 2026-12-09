//! Row dequantisation of the legacy, K-quant and ternary GGUF encodings.

use super::tensor::{type_name, type_spec};
use crate::dtype::Half;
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

/// Dequantise one contiguous row of a supported GGUF tensor type.
pub fn dequantize_row(ty: u32, row: &[u8], out: &mut [f32]) -> Result<()> {
    let cols = out.len();
    match ty {
        0 => {
            for (o, b) in out.iter_mut().zip(row.chunks_exact(4)) {
                *o = f32::from_le_bytes(b.try_into().expect("4 bytes"));
            }
        }
        1 | 30 => {
            let half = if ty == 1 { Half::F16 } else { Half::BF16 };
            for (o, b) in out.iter_mut().zip(row.chunks_exact(2)) {
                *o = half.decode(u16::from_le_bytes([b[0], b[1]]));
            }
        }
        2 | 3 | 6 | 7 | 8 | 9 | 20 => dequantize_legacy(ty, row, out)?,
        10 | 11 | 12 | 13 | 14 | 34 | 35 => {
            let (_, block_bytes, _) = type_spec(ty).expect("k-quant");
            for (rb, ob) in row.chunks_exact(block_bytes).zip(out.chunks_exact_mut(256)) {
                dequantize_superblock(ty, rb, ob)?;
            }
        }
        _ => bail!(Format, "GGUF type {ty} ({}) is not supported", type_name(ty)),
    }
    debug_assert_eq!(cols, out.len());
    Ok(())
}

/// Dequantise one 256-value superblock of a K-quant or ternary type.
fn dequantize_superblock(ty: u32, row: &[u8], out: &mut [f32]) -> Result<()> {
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

fn dequantize_legacy(ty: u32, row: &[u8], out: &mut [f32]) -> Result<()> {
    for (bi, chunk) in out.chunks_mut(32).enumerate() {
        let block_size = type_spec(ty).expect("legacy type").1;
        let b = &row[bi * block_size..(bi + 1) * block_size];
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
                const KVALUES: [f32; 16] =
                    [-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0];
                let d = h16(&b[0..2]);
                let qs = &b[2..18];
                for j in 0..16 {
                    chunk[j] = d * KVALUES[(qs[j] & 0xF) as usize];
                    chunk[j + 16] = d * KVALUES[(qs[j] >> 4) as usize];
                }
            }
            _ => unreachable!(),
        }
    }
    Ok(())
}

fn dequantize_q2_k(row: &[u8], out: &mut [f32]) -> Result<()> {
    if out.len() != 256 {
        bail!(Shape, "q2_k rows must have 256 values per superblock");
    }
    let scales = &row[..16];
    let qs = &row[16..80];
    let d = h16(&row[80..82]);
    let min = h16(&row[82..84]);
    let mut is = 0;
    let mut pos = 0;
    for q in qs.chunks_exact(32) {
        let mut shift = 0;
        for _ in 0..4 {
            let sc = scales[is];
            is += 1;
            let (dl, ml) = (d * (sc & 0xF) as f32, min * (sc >> 4) as f32);
            for l in 0..16 {
                out[pos] = dl * ((q[l] >> shift) & 3) as f32 - ml;
                pos += 1;
            }
            let sc = scales[is];
            is += 1;
            let (dl, ml) = (d * (sc & 0xF) as f32, min * (sc >> 4) as f32);
            for l in 0..16 {
                out[pos] = dl * ((q[l + 16] >> shift) & 3) as f32 - ml;
                pos += 1;
            }
            shift += 2;
        }
    }
    Ok(())
}

fn dequantize_q3_k(row: &[u8], out: &mut [f32]) -> Result<()> {
    if out.len() != 256 {
        bail!(Shape, "q3_k rows must have 256 values per superblock");
    }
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
    for q in qbase.chunks_exact(32) {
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
    Ok(())
}

fn dequantize_q45_k(ty: u32, row: &[u8], out: &mut [f32]) -> Result<()> {
    if out.len() != 256 {
        bail!(Shape, "q4_k/q5_k rows must have 256 values per superblock");
    }
    let d = h16(&row[0..2]);
    let min = h16(&row[2..4]);
    let scales = &row[4..16];
    let (qs, qh) = if ty == 12 { (&row[16..144], None) } else { (&row[48..176], Some(&row[16..48])) };
    let mut is = 0;
    let mut pos = 0;
    let (mut u1, mut u2) = (1u8, 2u8);
    for q in qs.chunks_exact(32) {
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
    Ok(())
}

fn dequantize_q6_k(row: &[u8], out: &mut [f32]) -> Result<()> {
    if out.len() != 256 {
        bail!(Shape, "q6_k rows must have 256 values per superblock");
    }
    let d = h16(&row[208..210]);
    let scales = &row[192..208];
    let mut pos = 0;
    for half in 0..2 {
        let ql = &row[half * 64..half * 64 + 64];
        let qh = &row[128 + half * 32..128 + half * 32 + 32];
        let sc = &scales[half * 8..half * 8 + 8];
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) as i8 as i32 - 32;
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
    Ok(())
}

fn dequantize_tq2(row: &[u8], out: &mut [f32]) -> Result<()> {
    if out.len() != 256 {
        bail!(Shape, "tq2_0 rows must have 256 values per block");
    }
    let d = h16(&row[64..66]);
    let mut pos = 0;
    for q in row[..64].chunks_exact(32) {
        for shift in [0, 2, 4, 6] {
            for &b in q {
                out[pos] = ((((b >> shift) & 3) as i32) - 1) as f32 * d;
                pos += 1;
            }
        }
    }
    Ok(())
}

fn dequantize_tq1(row: &[u8], out: &mut [f32]) -> Result<()> {
    if out.len() != 256 {
        bail!(Shape, "tq1_0 rows must have 256 values per block");
    }
    let d = h16(&row[52..54]);
    let pow3 = [1u8, 3, 9, 27, 81, 243];
    let qs = &row[..48];
    let mut pos = 0;
    for n in 0..5 {
        for &q0 in &qs[..32] {
            let q = q0.wrapping_mul(pow3[n]);
            let xi = ((q as u16 * 3) >> 8) as i32;
            out[pos] = (xi - 1) as f32 * d;
            pos += 1;
        }
    }
    for n in 0..5 {
        for &q0 in &qs[32..48] {
            let q = q0.wrapping_mul(pow3[n]);
            let xi = ((q as u16 * 3) >> 8) as i32;
            out[pos] = (xi - 1) as f32 * d;
            pos += 1;
        }
    }
    for n in 0..4 {
        for &q0 in &row[48..52] {
            let q = q0.wrapping_mul(pow3[n]);
            let xi = ((q as u16 * 3) >> 8) as i32;
            out[pos] = (xi - 1) as f32 * d;
            pos += 1;
        }
    }
    Ok(())
}

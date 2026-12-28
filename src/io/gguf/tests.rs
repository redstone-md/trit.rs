use super::*;
use crate::dtype::Half;

fn put_f16(out: &mut [u8], x: f32) {
    out[..2].copy_from_slice(&Half::F16.encode(x).to_le_bytes());
}

/// IQ4_NL: fp16 scale times the fixed nonlinear table, low nibble first
/// half / high nibble second half, verified against the ggml reference
/// layout (`y[j] = d·kvalues[qs[j]&0xf]`, `y[j+16] = d·kvalues[qs[j]>>4]`).
#[test]
fn dequantize_iq4nl_matches_reference_layout() {
    const KVALUES: [f32; 16] = [-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0];
    let mut row = vec![0u8; 18];
    // scale 0.5 in fp16
    row[0..2].copy_from_slice(&crate::dtype::Half::F16.encode(0.5).to_le_bytes());
    for j in 0..16 {
        row[2 + j] = (j as u8) | ((15 - j as u8) << 4);
    }
    let mut out = vec![0.0f32; 32];
    dequantize_row(20, &row, &mut out).expect("iq4nl dequantizes");
    for j in 0..16 {
        assert_eq!(out[j], 0.5 * KVALUES[j], "low nibble position {j}");
        assert_eq!(out[j + 16], 0.5 * KVALUES[15 - j], "high nibble position {j}");
    }
}

#[test]
fn dequantize_q4_0_matches_reference_layout() {
    let mut row = vec![0u8; 18];
    put_f16(&mut row, 0.5);
    for j in 0..16 {
        row[2 + j] = 15;
    }
    let mut out = [0.0; 32];
    dequantize_row(2, &row, &mut out).unwrap();
    assert_eq!(&out[..16], &[3.5; 16]);
    assert_eq!(&out[16..], &[-4.0; 16]);
}

#[test]
fn dequantize_q8_0_matches_reference_layout() {
    let mut row = vec![0u8; 34];
    put_f16(&mut row, 0.25);
    row[2..].copy_from_slice(&(0..32).map(|i| i as i8).map(|x| x as u8).collect::<Vec<_>>());
    let mut out = [0.0; 32];
    dequantize_row(8, &row, &mut out).unwrap();
    for (i, v) in out.iter().enumerate() {
        assert_eq!(*v, i as f32 * 0.25);
    }
}

#[test]
fn dequantize_tq2_preserves_ternary_codes() {
    let mut row = vec![0u8; 66];
    put_f16(&mut row[64..], 1.0);
    // Every 2-bit lane is 10 (+1): the first output of each shift group is +1.
    row[..64].fill(0b1010_1010);
    let mut out = [0.0; 256];
    dequantize_row(35, &row, &mut out).unwrap();
    assert!(out.iter().all(|&x| x == 1.0));
}

/// The ternary digits of a block of 128 values, and the values scaled.
fn trits(scale: f32) -> (Vec<u8>, Vec<f32>) {
    let codes: Vec<u8> = (0..128).map(|i| (i * 7 + i / 5) as u8 % 3).collect();
    let values = codes.iter().map(|&c| (f32::from(c) - 1.0) * scale).collect();
    (codes, values)
}

/// 2-bit codes, four per byte from the low bits up.
fn two_bit(codes: &[u8]) -> Vec<u8> {
    codes.chunks(4).map(|c| c.iter().enumerate().map(|(i, x)| x << (2 * i)).sum()).collect()
}

/// `Q2_0` (64 values) and `PQ2_0` (128): an fp16 scale, then the codes.
#[test]
fn dequantize_q2_0_reads_both_block_sizes() {
    let (codes, values) = trits(0.25);
    let mut out = vec![0.0; 128];
    let mut row = vec![0u8; 34];
    put_f16(&mut row, 0.25);
    row[2..].copy_from_slice(&two_bit(&codes));
    dequantize_row(142, &row, &mut out).unwrap();
    assert_eq!(out, values);
    // Two blocks of 64, the second with twice the scale.
    let mut row = vec![0u8; 36];
    for (b, codes) in codes.chunks(64).enumerate() {
        put_f16(&mut row[18 * b..], 0.25 * (b + 1) as f32);
        row[18 * b + 2..18 * (b + 1)].copy_from_slice(&two_bit(codes));
    }
    dequantize_row(42, &row, &mut out).unwrap();
    assert_eq!(out[..64], values[..64]);
    assert!(out[64..].iter().zip(&values[64..]).all(|(o, v)| *o == 2.0 * v));
}

/// `PTQ1_0`: 26 bytes of base-3 digits as ggml packs `TQ1_0` (interleaved
/// over 16, 8 and 2 bytes; the byte is the digits' fraction of 256, rounded
/// up), then the fp16 scale.
#[test]
fn dequantize_ptq1_0_reads_base_3_digits() {
    let (codes, values) = trits(0.5);
    let mut row = vec![0u8; 28];
    for (bytes, digits, first) in [(0..16, 5, 0), (16..24, 5, 80), (24..26, 4, 120)] {
        let n = bytes.len();
        for (j, byte) in bytes.enumerate() {
            // Four digits are packed as five, the last one zero.
            let q = (0..5).fold(0u32, |q, k| 3 * q + if k < digits { u32::from(codes[first + k * n + j]) } else { 0 });
            row[byte] = (q * 256).div_ceil(243) as u8;
        }
    }
    put_f16(&mut row[26..], 0.5);
    let mut out = vec![0.0; 128];
    dequantize_row(143, &row, &mut out).unwrap();
    assert_eq!(out, values);
}

/// `Q1_0`: an fp16 scale, then one bit per value from the low bit up, set
/// for `+scale`.
#[test]
fn dequantize_q1_0_reads_signs() {
    let mut row = vec![0u8; 18];
    put_f16(&mut row, 0.5);
    (row[2], row[17]) = (0b0000_0101, 0b1000_0000);
    let mut out = vec![0.0; 128];
    dequantize_row(41, &row, &mut out).unwrap();
    let set: Vec<usize> = (0..128).filter(|&i| out[i] == 0.5).collect();
    assert_eq!(set, [0, 2, 127]);
    assert!(out.iter().all(|x| x.abs() == 0.5));
}

/// The row must hold exactly the blocks of the requested values: short and
/// long rows, partial blocks and unknown types are errors, never a slicing
/// panic or an output tail left unwritten.
#[test]
fn dequantize_row_rejects_mismatched_lengths() {
    for (ty, row_bytes, values) in [
        (2, 18, 64),    // one q4_0 block for two
        (2, 54, 64),    // three q4_0 blocks for two
        (2, 18, 16),    // half a q4_0 block
        (0, 4, 8),      // one f32 for eight
        (1, 18, 8),     // nine f16 for eight
        (35, 66, 300),  // a tq2_0 superblock and a partial one
        (12, 144, 0),   // a q4_k superblock for nothing
        (142, 34, 64),  // half a pq2_0 block
        (143, 27, 128), // a ptq1_0 block without its last byte
        (99, 4, 1),     // unknown type
    ] {
        let mut out = vec![7.0; values];
        let r = dequantize_row(ty, &vec![0u8; row_bytes], &mut out);
        assert!(r.is_err(), "type {ty}: {row_bytes} bytes for {values} values accepted");
    }
}

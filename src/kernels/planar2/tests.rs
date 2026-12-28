use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;

/// Random codes (never the unused `0b11`) for `blocks` blocks.
fn random_row(rng: &mut StdRng, blocks: usize) -> Vec<u8> {
    (0..blocks * PLANAR_BLOCK_BYTES).map(|_| (0..4).map(|g| rng.gen_range(0..3u8) << (2 * g)).sum()).collect()
}

fn random_levels(rng: &mut StdRng, len: usize) -> Vec<i8> {
    (0..len).map(|_| rng.gen_range(-127..=127)).collect()
}

/// Code of weight `i` of a packed row.
fn code(row: &[u8], i: usize) -> i32 {
    let (blk, r) = (i / PLANAR_BLOCK, i % PLANAR_BLOCK);
    ((row[blk * PLANAR_BLOCK_BYTES + r % PLANAR_BLOCK_BYTES] >> (2 * (r / PLANAR_BLOCK_BYTES))) & 0b11) as i32
}

/// `Σ code · x` of block `blk`, straight from the layout definition.
fn block_dot(row: &[u8], x: &[i8], blk: usize) -> i32 {
    (blk * PLANAR_BLOCK..(blk + 1) * PLANAR_BLOCK).map(|i| code(row, i) * x[i] as i32).sum()
}

/// Every implementation this CPU can run.
fn isas() -> Vec<Isa> {
    Isa::available()
}

#[test]
fn tiles_split_tokens_evenly() {
    for tokens in 0..40 {
        let tiles: Vec<_> = tiles(tokens).collect();
        assert_eq!(tiles.iter().map(|t| t.1).sum::<usize>(), tokens);
        assert!(tiles.iter().all(|&(_, n)| n <= MAX_TILE && n + 1 >= tiles[0].1));
        assert!(tiles.windows(2).all(|w| w[0].0 + w[0].1 == w[1].0));
    }
}

#[test]
fn sums_match_layout_definition_exactly() {
    let mut rng = StdRng::seed_from_u64(7);
    for isa in isas() {
        for blocks in [1, 2, 3, 5, 9, 17] {
            let row = random_row(&mut rng, blocks);
            for tokens in 1..=MAX_TILE {
                // Rows longer than the weights (padding) must be ignored.
                let xs: Vec<Vec<i8>> = (0..tokens).map(|_| random_levels(&mut rng, (blocks + 1) * PLANAR_BLOCK)).collect();
                let refs: Vec<&[i8]> = xs.iter().map(|x| x.as_slice()).collect();
                let mut got = vec![0; tokens];
                sums(isa, &row, &refs, &mut got);
                let want: Vec<i32> = xs.iter().map(|x| (0..blocks).map(|b| block_dot(&row, x, b)).sum()).collect();
                assert_eq!(got, want, "{isa:?}, {blocks} blocks, {tokens} tokens");
            }
        }
    }
}

#[test]
fn extreme_levels_do_not_saturate() {
    let row = vec![0b10_10_10_10u8; 4 * PLANAR_BLOCK_BYTES];
    for isa in isas() {
        for level in [127i8, -127, -128] {
            let x = vec![level; 4 * PLANAR_BLOCK];
            let mut got = [0];
            sums(isa, &row, &[&x], &mut got);
            assert_eq!(got[0], 2 * level as i32 * 4 * PLANAR_BLOCK as i32, "{isa:?}");
        }
    }
}

/// Block-scaled operands with power-of-two scales, so that every product
/// and partial sum is exact in `f32` whatever the summation order.
struct Scaled {
    x: Vec<i8>,
    scales: Vec<f32>,
    offsets: Vec<f32>,
}

fn power_of_two(rng: &mut StdRng) -> f32 {
    2.0f32.powi(rng.gen_range(-1..=1))
}

/// Weight scales of `blocks` blocks, zero padded.
fn weight_scales(rng: &mut StdRng, blocks: usize, scale: impl Fn(&mut StdRng) -> f32) -> Vec<f32> {
    let mut w_scales = vec![0.0; blocks.next_multiple_of(SCALE_PAD)];
    w_scales[..blocks].iter_mut().for_each(|s| *s = scale(rng));
    w_scales
}

impl Scaled {
    fn random(rng: &mut StdRng, blocks: usize, scale: impl Fn(&mut StdRng) -> f32) -> Self {
        let x = random_levels(rng, blocks * PLANAR_BLOCK);
        let padded = blocks.next_multiple_of(SCALE_PAD);
        let mut scales = vec![0.0; padded];
        let mut offsets = vec![0.0; padded];
        for b in 0..blocks {
            scales[b] = scale(rng);
            offsets[b] = scales[b] * x[b * PLANAR_BLOCK..(b + 1) * PLANAR_BLOCK].iter().map(|&v| v as f32).sum::<f32>();
        }
        Self { x, scales, offsets }
    }

    fn token(&self) -> ScaledToken<'_> {
        ScaledToken { x: &self.x, scales: &self.scales, offsets: &self.offsets }
    }
}

#[test]
fn scaled_matches_layout_definition_exactly() {
    let mut rng = StdRng::seed_from_u64(8);
    for isa in isas() {
        for blocks in [1, 4, 7, 8, 9, 16, 21] {
            let row = random_row(&mut rng, blocks);
            let w_scales = weight_scales(&mut rng, blocks, power_of_two);
            for tokens in 1..=MAX_TILE {
                let ops: Vec<Scaled> = (0..tokens).map(|_| Scaled::random(&mut rng, blocks, power_of_two)).collect();
                let x: Vec<ScaledToken> = ops.iter().map(Scaled::token).collect();
                let mut partials = vec![[0.0; 8]; tokens];
                scaled(isa, &row, &w_scales, &x, &mut partials);
                let got: Vec<f32> = partials.iter().map(finish).collect();
                let want: Vec<f32> = ops
                    .iter()
                    .map(|o| {
                        (0..blocks)
                            .map(|b| {
                                let sum: i32 = o.x[b * PLANAR_BLOCK..(b + 1) * PLANAR_BLOCK].iter().map(|&v| v as i32).sum();
                                w_scales[b] * o.scales[b] * (block_dot(&row, &o.x, b) - sum) as f32
                            })
                            .sum()
                    })
                    .collect();
                assert_eq!(got, want, "{isa:?}, {blocks} blocks, {tokens} tokens");
            }
        }
    }
}

#[test]
fn chunked_rows_give_the_same_partial_sums() {
    let mut rng = StdRng::seed_from_u64(9);
    let scale = |rng: &mut StdRng| rng.gen_range(0.01..2.0f32);
    for isa in isas() {
        for blocks in [CHUNK_BLOCKS + 1, 2 * CHUNK_BLOCKS, 136] {
            let row = random_row(&mut rng, blocks);
            let w_scales = weight_scales(&mut rng, blocks, scale);
            for tokens in 1..=MAX_TILE {
                let ops: Vec<Scaled> = (0..tokens).map(|_| Scaled::random(&mut rng, blocks, scale)).collect();
                let x: Vec<ScaledToken> = ops.iter().map(Scaled::token).collect();
                let mut whole = vec![[0.0; 8]; tokens];
                scaled(isa, &row, &w_scales, &x, &mut whole);
                let mut chunked = vec![[0.0; 8]; tokens];
                for c in chunks(blocks) {
                    let x: Vec<ScaledToken> = x.iter().map(|t| t.from_block(c.start)).collect();
                    let bytes = &row[c.start * PLANAR_BLOCK_BYTES..c.end * PLANAR_BLOCK_BYTES];
                    scaled(isa, bytes, &w_scales[c.start..], &x, &mut chunked);
                }
                assert_eq!(whole, chunked, "{isa:?}, {blocks} blocks, {tokens} tokens");
            }
        }
    }
}

#[test]
fn row_runs_equal_the_per_row_path_bit_for_bit() {
    use crate::dtype::Half;
    let mut rng = StdRng::seed_from_u64(10);
    let scale = |rng: &mut StdRng| rng.gen_range(0.01..2.0f32);
    for isa in isas() {
        // Even and odd numbers of rows: a kernel may take several at once.
        for (n, (blocks, with_blocks)) in
            [1, 2, 3, 4, 7].into_iter().flat_map(|n| [(8, true), (16, true), (24, true), (5, false), (16, false)].map(|b| (n, b)))
        {
            let rows: Vec<u8> = (0..n).flat_map(|_| random_row(&mut rng, blocks)).collect();
            let raw: Vec<u8> = (0..n * blocks).flat_map(|_| Half::F16.encode(scale(&mut rng)).to_le_bytes()).collect();
            let tensor = scale(&mut rng);
            let row_scales = RowScales { blocks: with_blocks.then_some(raw.as_slice()), tensor };
            let row_bytes = blocks * PLANAR_BLOCK_BYTES;
            for tokens in 1..=MAX_TILE {
                let ops: Vec<Scaled> = (0..tokens).map(|_| Scaled::random(&mut rng, blocks, scale)).collect();
                let x: Vec<ScaledToken> = ops.iter().map(Scaled::token).collect();
                let mut got = vec![0.0; n * tokens];
                if !scaled_rows(isa, &rows, row_bytes, row_scales, &x, &mut got) {
                    continue;
                }
                let mut want = Vec::new();
                for r in 0..n {
                    let mut w_scales = vec![0.0; blocks.next_multiple_of(SCALE_PAD)];
                    if with_blocks {
                        crate::kernels::half::scale(Half::F16, tensor, &raw[r * blocks * 2..], &mut w_scales[..blocks]);
                    } else {
                        w_scales[..blocks].fill(tensor);
                    }
                    let mut partials = vec![[0.0; 8]; tokens];
                    scaled(isa, &rows[r * row_bytes..(r + 1) * row_bytes], &w_scales, &x, &mut partials);
                    want.extend(partials.iter().map(finish));
                }
                assert_eq!(got, want, "{isa:?}, {n} rows of {blocks} blocks (block scales: {with_blocks}), {tokens} tokens");
            }
        }
    }
}

#[test]
fn tile_runs_equal_one_call_per_row() {
    let mut rng = StdRng::seed_from_u64(11);
    let scale = |rng: &mut StdRng| rng.gen_range(0.01..2.0f32);
    let (n, blocks, chunk) = (3, 24, 8..16);
    let stride = blocks * PLANAR_BLOCK_BYTES;
    let rows: Vec<u8> = (0..n).flat_map(|_| random_row(&mut rng, blocks)).collect();
    let scales: Vec<f32> = (0..n).flat_map(|_| weight_scales(&mut rng, blocks, scale)).collect();
    let scale_stride = scales.len() / n;
    for isa in isas() {
        for tokens in 1..=MAX_TILE {
            let ops: Vec<Scaled> = (0..tokens).map(|_| Scaled::random(&mut rng, blocks, scale)).collect();
            let x: Vec<ScaledToken> = ops.iter().map(|o| o.token().from_block(chunk.start)).collect();
            let run = TileRows {
                bytes: &rows[chunk.start * PLANAR_BLOCK_BYTES..],
                rows: n,
                stride,
                len: chunk.len() * PLANAR_BLOCK_BYTES,
                scales: &scales[chunk.start..],
                scale_stride,
            };
            let acc_stride = tokens + 1;
            let mut got = vec![[0.0; 8]; n * acc_stride];
            scaled_tile(isa, run, &x, &mut got, acc_stride);
            for r in 0..n {
                let mut want = vec![[0.0; 8]; tokens];
                let row = &rows[r * stride..][chunk.start * PLANAR_BLOCK_BYTES..chunk.end * PLANAR_BLOCK_BYTES];
                scaled(isa, row, &scales[r * scale_stride + chunk.start..], &x, &mut want);
                assert_eq!(got[r * acc_stride..][..tokens], want[..], "{isa:?}, row {r}, {tokens} tokens");
                assert_eq!(got[r * acc_stride + tokens], [0.0; 8], "{isa:?}: outside the tile");
            }
        }
    }
}

#[test]
fn tile_offsets_that_overflow_are_rejected_on_every_isa() {
    use crate::testing::panic_message;
    // Rows of one block of zero weights against a token of ones.
    let rows = vec![0x55u8; 3 * PLANAR_BLOCK_BYTES];
    let (ones, zeros, xs) = (vec![1.0f32; 2 * SCALE_PAD], vec![0.0f32; SCALE_PAD], vec![1i8; PLANAR_BLOCK]);
    let token = [ScaledToken { x: &xs, scales: &ones, offsets: &zeros }];
    let tile = TileRows { bytes: &rows, rows: 2, stride: PLANAR_BLOCK_BYTES, len: PLANAR_BLOCK_BYTES, scales: &ones, scale_stride: 0 };
    let rejected = |f: &mut dyn FnMut(), what: &str| panic_message(f).is_some_and(|m| m.contains(what));
    for isa in isas() {
        // `1 · usize::MAX + 1` wraps to 0: the outputs of row 1 would land just before `acc`.
        let mut backing = [[0.0; 8]; 2];
        let (head, acc) = backing.split_at_mut(1);
        assert!(rejected(&mut || scaled_tile(isa, tile, &token, acc, usize::MAX), "one output per row and token"), "{isa:?}");
        assert_eq!(head[0], [0.0; 8], "{isa:?} wrote outside `acc`");
        // Row and scale offsets of the last row that wrap back into the buffers.
        let mut acc = [[0.0; 8]; 3];
        let wrapped = TileRows { rows: 3, stride: 1 << (usize::BITS - 1), ..tile };
        assert!(rejected(&mut || scaled_tile(isa, wrapped, &token, &mut acc, 1), "weight rows out of range"), "{isa:?}");
        let wrapped = TileRows { rows: 3, scale_stride: 1 << (usize::BITS - 1), ..tile };
        assert!(rejected(&mut || scaled_tile(isa, wrapped, &token, &mut acc, 1), "weight scales must be padded"), "{isa:?}");
    }
}

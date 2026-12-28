use std::time::Instant;

use super::*;
use crate::testing::{assert_close, randn_vec};

#[test]
fn causal_first_token_copies_value() {
    let s = AttentionShape::contiguous(1, 2, 2, 2, 1, 2, true);
    let q = vec![1.0; 8];
    let k = [0.5, 0.1, -0.3, 0.2];
    let v = [1.0, 2.0, 3.0, 4.0];
    let mut out = vec![0.0; 8];
    forward(&s, &q, &k[..], &v[..], &mut out, None);
    assert_eq!(&out[..4], &[1.0, 2.0, 1.0, 2.0]);
    assert!(out[4] > 1.0 && out[4] < 3.0);
}

#[test]
fn decode_against_cache_matches_full() {
    let (t, hq, hkv, d) = (5, 4, 2, 8);
    let (q, k, v) = (randn_vec(t * hq * d, 2), randn_vec(t * hkv * d, 3), randn_vec(t * hkv * d, 4));
    let full = AttentionShape::contiguous(1, t, t, hq, hkv, d, true);
    let mut out = vec![0.0; q.len()];
    forward(&full, &q, &k[..], &v[..], &mut out, None);

    let last = AttentionShape::contiguous(1, 1, t, hq, hkv, d, true);
    let mut out_last = vec![0.0; hq * d];
    forward(&last, &q[(t - 1) * hq * d..], &k[..], &v[..], &mut out_last, None);
    assert_close(&out_last, &out[(t - 1) * hq * d..], 1e-5);
}

#[test]
fn grouped_inference_heads_match_training_heads_bit_for_bit() {
    // Inference sweeps the keys once for all query heads of a kv head,
    // training once per query head: the same sums in the same order.
    let (t, hq, hkv, d) = (6, 8, 2, 16);
    let (q, k, v) = (randn_vec(t * hq * d, 11), randn_vec(t * hkv * d, 12), randn_vec(t * hkv * d, 13));
    let s = AttentionShape::contiguous(1, t, t, hq, hkv, d, true).with_window(Some(3));
    let (mut grouped, mut single) = (vec![0.0; q.len()], vec![0.0; q.len()]);
    forward(&s, &q, &k[..], &v[..], &mut grouped, None);
    forward(&s, &q, &k[..], &v[..], &mut single, Some(&mut vec![0.0; s.probs_numel()]));
    assert_eq!(grouped, single);
}

#[test]
fn sliding_window_matches_explicit_truncation() {
    let (t, hq, hkv, d, w) = (9, 2, 1, 8, 3);
    let (q, k, v) = (randn_vec(t * hq * d, 8), randn_vec(t * hkv * d, 9), randn_vec(t * hkv * d, 10));
    let windowed = AttentionShape::contiguous(1, t, t, hq, hkv, d, true).with_window(Some(w));
    let mut out = vec![0.0; q.len()];
    forward(&windowed, &q, &k[..], &v[..], &mut out, None);
    // The last query sees exactly the last w + 1 keys.
    let keep = (t - w - 1) * hkv * d;
    let last = AttentionShape::contiguous(1, 1, w + 1, hq, hkv, d, true);
    let mut want = vec![0.0; hq * d];
    forward(&last, &q[(t - 1) * hq * d..], &k[keep..], &v[keep..], &mut want, None);
    assert_close(&out[(t - 1) * hq * d..], &want, 1e-5);
}

#[test]
fn half_keys_and_values_match_f32() {
    let (t, hq, hkv, d) = (7, 4, 2, 24);
    let (q, k, v) = (randn_vec(t * hq * d, 5), randn_vec(t * hkv * d, 6), randn_vec(t * hkv * d, 7));
    let s = AttentionShape::contiguous(1, t, t, hq, hkv, d, true);
    let mut want = vec![0.0; q.len()];
    forward(&s, &q, &k[..], &v[..], &mut want, None);
    for half in [Half::F16, Half::BF16] {
        let encode = |x: &[f32]| {
            let mut bytes = vec![0; x.len() * HALF_BYTES];
            half.encode_into(x, &mut bytes);
            bytes
        };
        let (kb, vb) = (encode(&k), encode(&v));
        let mut got = vec![0.0; q.len()];
        forward(&s, &q, &HalfBuffer { data: &kb, half }, &HalfBuffer { data: &vb, half }, &mut got, None);
        assert_close(&got, &want, if half == Half::F16 { 5e-3 } else { 3e-2 });
    }
}

/// 16-bit keys or values read only through the per-row `dot` and `axpy` of
/// [`HalfBuffer`] (the generic [`attend_rows`]): the arithmetic the 16-bit
/// kernel must reproduce bit for bit. Query rows come in tiles of `TILE`.
struct PerRow<'a, const TILE: usize = 1>(HalfBuffer<'a>);

impl<const TILE: usize> KvBuffer for PerRow<'_, TILE> {
    fn dot(&self, q: &[f32], at: usize) -> f32 {
        self.0.dot(q, at)
    }

    fn axpy(&self, a: f32, at: usize, out: &mut [f32]) {
        self.0.axpy(a, at, out)
    }

    fn tile_rows(&self, _group: usize, _d: usize) -> RangeInclusive<usize> {
        1..=TILE
    }
}

/// 16-bit keys or values whose queries run in tiles of up to `most` rows
/// whether that is faster or not, on AVX-512 or AVX2; one row at a time
/// through the kernel of [`HalfBuffer`].
#[cfg(target_arch = "x86_64")]
struct Tiles<'a> {
    buf: HalfBuffer<'a>,
    most: usize,
    avx512: bool,
}

#[cfg(target_arch = "x86_64")]
impl KvBuffer for Tiles<'_> {
    fn dot(&self, q: &[f32], at: usize) -> f32 {
        self.buf.dot(q, at)
    }

    fn axpy(&self, a: f32, at: usize, out: &mut [f32]) {
        self.buf.axpy(a, at, out)
    }

    fn attend<F: Fn(usize) -> usize>(&self, v: &Self, t: &Task<F>, p: &mut [f32], o: &mut [f32]) {
        self.buf.attend(&v.buf, t, p, o)
    }

    fn tile_rows(&self, _group: usize, _d: usize) -> RangeInclusive<usize> {
        1..=self.most
    }

    fn attend_tile<F: Fn(usize) -> usize, V: Fn(usize) -> Range<usize>>(
        &self,
        v: &Self,
        t: &Tile<F, V>,
        scratch: &mut Scratch,
        o: &mut [f32],
    ) {
        blocked::attend(&self.buf, &v.buf, t, scratch, o, self.avx512)
    }
}

/// Random queries and 16-bit keys and values for `s`.
struct Inputs {
    q: Vec<f32>,
    k: Vec<u8>,
    v: Vec<u8>,
    half: Half,
}

impl Inputs {
    fn new(s: &AttentionShape, half: Half, seed: u64) -> Self {
        let kv = s.batch * s.kv_batch_stride;
        let encode = |x: Vec<f32>| {
            let mut bytes = vec![0; x.len() * HALF_BYTES];
            half.encode_into(&x, &mut bytes);
            bytes
        };
        Self { q: randn_vec(s.q_numel(), seed), k: encode(randn_vec(kv, seed + 1)), v: encode(randn_vec(kv, seed + 2)), half }
    }

    fn keys(&self) -> HalfBuffer<'_> {
        HalfBuffer { data: &self.k, half: self.half }
    }

    fn values(&self) -> HalfBuffer<'_> {
        HalfBuffer { data: &self.v, half: self.half }
    }

    /// Bits of [`forward`]'s outputs over the keys and values `k` and `v`.
    fn run<K: KvBuffer>(&self, s: &AttentionShape, k: &K, v: &K) -> Vec<u32> {
        let mut out = vec![f32::NAN; s.q_numel()];
        forward(s, &self.q, k, v, &mut out, None);
        out.iter().map(|v| v.to_bits()).collect()
    }

    /// The keys and values in [`Tiles`] of up to `most` query rows.
    #[cfg(target_arch = "x86_64")]
    fn tiles(&self, most: usize, avx512: bool) -> [Tiles<'_>; 2] {
        [self.keys(), self.values()].map(|buf| Tiles { buf, most, avx512 })
    }

    /// [`Self::run`] through the 16-bit kernel (`per_row` false) or the
    /// per-row calls.
    fn forward(&self, s: &AttentionShape, per_row: bool) -> Vec<u32> {
        if per_row {
            self.run(s, &PerRow::<1>(self.keys()), &PerRow(self.values()))
        } else {
            self.run(s, &self.keys(), &self.values())
        }
    }

    /// [`Self::forward`] for [`forward_indexed`].
    fn indexed(&self, s: &AttentionShape, indices: &[&[u32]], per_row: bool) -> Vec<u32> {
        let mut out = vec![f32::NAN; s.q_numel()];
        if per_row {
            forward_indexed(s, &self.q, &PerRow::<1>(self.keys()), &PerRow(self.values()), indices, &mut out);
        } else {
            forward_indexed(s, &self.q, &self.keys(), &self.values(), indices, &mut out);
        }
        out.iter().map(|v| v.to_bits()).collect()
    }
}

/// Head sizes with and without 32- and 8-element remainders, and query heads
/// per kv head covering every head block of the kernel.
const DIMS: [usize; 5] = [64, 80, 128, 256, 72];
const GROUPS: [usize; 6] = [1, 2, 3, 4, 7, 8];

#[test]
fn half_kernel_matches_per_row_calls_bit_for_bit() {
    let mut seed = 100;
    for half in [Half::F16, Half::BF16] {
        for (d, g) in DIMS.into_iter().flat_map(|d| GROUPS.map(|g| (d, g))) {
            // (batch, q_len, keys before the queries, window, causal); the
            // long cases span several key blocks.
            let short =
                (1..=9).flat_map(|t| [(1, t, 0, None, true), (2, t, 13, None, true), (2, t, 13, Some(4), true), (1, t, 3, None, false)]);
            for (batch, q_len, past, window, causal) in
                short.chain([(2, 70, 13, None, true), (2, 70, 0, Some(40), true), (2, 1, 299, None, true)])
            {
                let kv_len = q_len + past;
                let mut s = AttentionShape::contiguous(batch, q_len, kv_len, 2 * g, 2, d, causal).with_window(window);
                // A cache with room past the attended positions.
                s.kv_batch_stride = (kv_len + 5) * 2 * d;
                seed += 3;
                let x = Inputs::new(&s, half, seed);
                assert!(x.forward(&s, false) == x.forward(&s, true), "{half:?} d={d} g={g} {s:?}");
            }
        }
    }
}

/// Whether to use AVX-512, for every kind of query tile this CPU can run.
#[cfg(target_arch = "x86_64")]
fn instruction_sets() -> impl Iterator<Item = bool> {
    [(false, half::has_simd()), (true, half::has_avx512())].into_iter().filter_map(|(avx512, ok)| ok.then_some(avx512))
}

#[cfg(target_arch = "x86_64")]
#[test]
fn queries_run_in_tiles_only_where_that_saves_widening() {
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    // Query rows per tile of a batch of `q_len` tokens on one thread.
    let rows = |q_len, group, d, avx512| {
        let s = AttentionShape::contiguous(1, q_len, 4096, group, 1, d, true);
        one.install(|| s.rows_per_tile(blocked::tile_rows(group, d, avx512)))
    };
    for avx512 in [false, true] {
        for (group, d) in [(1, 64), (1, 128), (2, 128), (3, 128), (4, 128), (4, 256)] {
            assert_eq!(rows(512, group, d, avx512), 16, "{group} heads of {d}, AVX-512 {avx512}");
        }
        // A few drafted tokens save less than a long prompt.
        assert_eq!([2, 4].map(|q| rows(q, 1, 128, avx512)), [2, 4]);
        assert_eq!([2, 4].map(|q| rows(q, 2, 128, avx512)), [1, 4]);
        assert_eq!([4, 8].map(|q| rows(q, 2, 64, avx512)), [1, 8]);
        assert_eq!(rows(4, 4, 128, avx512), 1);
        // No block holds a row this long.
        assert_eq!(rows(512, 1, 8192, avx512), 1);
    }
    for (group, d) in [(4, 64), (7, 64), (8, 128), (8, 256), (16, 128), (32, 128), (32, 256)] {
        assert_eq!(rows(512, group, d, false), 1, "{group} heads of {d} on AVX2");
    }
    assert_eq!([(8, 128), (8, 256), (8, 64), (32, 128)].map(|(g, d)| rows(512, g, d, true)), [16, 16, 1, 1]);
}

#[test]
fn query_tiles_match_per_row_calls_bit_for_bit() {
    let pools = [1, 4].map(|n| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap());
    let mut seed = 5000;
    // Every number of query rows a tile can split into, over key counts that
    // are no multiple of a block, windows shorter and longer than a tile, and
    // widths with 32-, 16- and 8-element remainders and an odd tail.
    for (q_len, past, window, causal) in (1..=40)
        .flat_map(|t| [(t, 0, None, true), (t, 101, None, true), (t, 0, Some(5), true), (t, 77, Some(50), true), (t, 9, None, false)])
    {
        seed += 3;
        let (half, batch) = ([Half::F16, Half::BF16][seed as usize % 2], 1 + q_len % 3);
        for (g, d) in [1, 2, 4].into_iter().zip([[128, 64, 20], [72, 128, 5], [61, 48, 256]][q_len % 3]) {
            let kv_len = q_len + past;
            let mut s = AttentionShape::contiguous(batch, q_len, kv_len, 2 * g, 2, d, causal).with_window(window);
            s.kv_batch_stride = (kv_len + 5) * 2 * d;
            let x = Inputs::new(&s, half, seed);
            let want = x.forward(&s, true);
            for pool in &pools {
                let threads = pool.current_num_threads();
                assert!(pool.install(|| x.forward(&s, false)) == want, "{half:?} on {threads} threads: {s:?}");
                #[cfg(target_arch = "x86_64")]
                for avx512 in instruction_sets() {
                    let [k, v] = x.tiles(16, avx512);
                    let got = pool.install(|| x.run(&s, &k, &v));
                    assert!(got == want, "{half:?} tiles, AVX-512 {avx512}, {threads} threads: {s:?}");
                }
            }
            // The default of a buffer without a kernel of its own.
            assert!(x.run(&s, &PerRow::<7>(x.keys()), &PerRow(x.values())) == want, "{half:?} row by row: {s:?}");
        }
    }
}

#[test]
fn values_outside_a_query_s_keys_never_reach_it() {
    // An infinite or NaN value a query may not see must not turn its output
    // into NaN through a zero weight.
    let (t, d) = (20, 64);
    let s = AttentionShape::contiguous(1, t, t, 2, 1, d, true).with_window(Some(3));
    let mut x = Inputs::new(&s, Half::F16, 77);
    let inf = Half::F16.encode(f32::INFINITY).to_le_bytes();
    x.v[10 * d * HALF_BYTES..][..HALF_BYTES].copy_from_slice(&inf);
    let out: Vec<f32> = x.forward(&s, false).into_iter().map(f32::from_bits).collect();
    for (r, row) in out.chunks(2 * d).enumerate() {
        assert_eq!(row.iter().all(|v| v.is_finite()), !(10..=13).contains(&r), "query {r}");
    }
}

#[test]
fn indexed_half_kernel_matches_per_row_calls_bit_for_bit() {
    let (batch, q_len, kv_len) = (2, 3, 150);
    for half in [Half::F16, Half::BF16] {
        for (d, g) in DIMS.into_iter().flat_map(|d| GROUPS.map(|g| (d, g))) {
            let s = AttentionShape::contiguous(batch, q_len, kv_len, 2 * g, 2, d, false);
            let x = Inputs::new(&s, half, (d * g) as u64);
            // Unsorted positions, repeats included; 0 to 140 per row.
            let lists: Vec<Vec<u32>> =
                (0..batch * q_len).map(|r| (0..r * r * 4).map(|j| ((j * j + 7 * r) % kv_len) as u32).collect()).collect();
            let indices: Vec<&[u32]> = lists.iter().map(Vec::as_slice).collect();
            assert!(x.indexed(&s, &indices, false) == x.indexed(&s, &indices, true), "{half:?} d={d} g={g}");
        }
    }
}

#[test]
fn half_kernel_output_of_a_token_does_not_depend_on_its_batch() {
    // Speculative decoding verifies drafted tokens in one batch: each must get
    // the outputs it would get decoded alone.
    let (t, hq, hkv, d) = (12, 8, 2, 128);
    let full = AttentionShape::contiguous(1, t, t, hq, hkv, d, true).with_window(Some(6));
    let x = Inputs::new(&full, Half::F16, 21);
    let want = x.forward(&full, false);
    for first in 1..t {
        let part = AttentionShape::contiguous(1, t - first, t, hq, hkv, d, true).with_window(Some(6));
        let tail = Inputs { q: x.q[first * hq * d..].to_vec(), k: x.k.clone(), v: x.v.clone(), half: x.half };
        assert!(tail.forward(&part, false) == want[first * hq * d..], "queries from {first} on");
    }
}

/// Best time of `runs` runs of `f`, in microseconds.
fn best_us(runs: usize, mut f: impl FnMut()) -> f64 {
    (0..runs)
        .map(|_| {
            let start = Instant::now();
            f();
            start.elapsed().as_secs_f64() * 1e6
        })
        .fold(f64::INFINITY, f64::min)
}

#[test]
#[ignore = "micro-benchmark: cargo test --release --lib half_attention_speed -- --ignored --nocapture"]
fn half_attention_speed() {
    // Bonsai-like geometry: 16 query heads, 8 kv heads of 128, f16 cache.
    let (hq, hkv, d) = (16, 8, 128);
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    for (name, q_len, kv_len, runs) in
        [("prefill 256", 256, 256, 40), ("prefill 64 at 4096", 64, 4096, 4), ("decode at 4096", 1, 4096, 200)]
    {
        let s = AttentionShape::contiguous(1, q_len, kv_len, hq, hkv, d, true);
        let x = Inputs::new(&s, Half::F16, 1);
        let (k, v, rk, rv) = (x.keys(), x.values(), PerRow::<1>(x.keys()), PerRow(x.values()));
        let mut out = vec![0.0; s.q_numel()];
        for threads in ["pool", "1 thread"] {
            let mut time = |per_row: bool| {
                let run = || {
                    if per_row {
                        forward(&s, &x.q, &rk, &rv, &mut out, None)
                    } else {
                        forward(&s, &x.q, &k, &v, &mut out, None)
                    }
                };
                match threads {
                    "pool" => best_us(runs, run),
                    _ => one.install(|| best_us(runs, run)),
                }
            };
            // Interleaved, so both see the same noise.
            let (mut old, mut new) = (f64::INFINITY, f64::INFINITY);
            for _ in 0..5 {
                old = old.min(time(true));
                new = new.min(time(false));
            }
            println!("{name} ({threads}): per-row calls {old:.0} us, kernel {new:.0} us, {:.2}x", old / new);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
#[ignore = "micro-benchmark: cargo test --release --lib query_tile_speed -- --ignored --nocapture"]
fn query_tile_speed() {
    // Tiles of up to 16 query rows against a row at a time, on one thread: the
    // measurements behind `blocked::tile_rows`.
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    for (g, d) in [1, 2, 3, 4, 6, 8, 16, 32].into_iter().flat_map(|g| [64, 128, 256].map(|d| (g, d))) {
        for (q_len, kv_len) in [(512, 512), (64, 4096), (2, 1024), (4, 1024), (8, 1024)] {
            let hkv = (8 / g).max(1);
            let s = AttentionShape::contiguous(1, q_len, kv_len, g * hkv, hkv, d, true);
            let x = Inputs::new(&s, Half::F16, 1);
            let mut out = vec![0.0; s.q_numel()];
            let mut time = |most, avx512| {
                let [k, v] = x.tiles(most, avx512);
                one.install(|| best_us(3, || forward(&s, &x.q, &k, &v, &mut out, None)))
            };
            for avx512 in instruction_sets() {
                // Interleaved, so both see the same noise.
                let (mut rows, mut tiles) = (f64::INFINITY, f64::INFINITY);
                for _ in 0..7 {
                    rows = rows.min(time(1, avx512));
                    tiles = tiles.min(time(16, avx512));
                }
                let used = one.install(|| s.rows_per_tile(blocked::tile_rows(g, d, avx512))) > 1;
                let isa = if avx512 { "AVX-512" } else { "AVX2" };
                println!("{g} x {d}, {q_len} queries, {kv_len} keys, {isa}: {:.2}x, tiles used: {used}", rows / tiles);
            }
        }
    }
}

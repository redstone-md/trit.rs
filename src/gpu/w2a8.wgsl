// W2A8 matrix product: packed two-bit ternary weights × int8 activations of
// a tile of tokens (see `matmul.rs` for the operand layout). `matmul.rs`
// prepends the `requires` directive and the ROWS, LANES and TILE constants.
//
// A workgroup owns ROWS rows and TILE tokens. The LANES invocations of a row
// split its 128-column blocks (lane l takes blocks l, l + LANES, ...). Each
// loads the 32 bytes of a block once, decodes them into the codes
// `w + 1 ∈ {0, 1, 2}` of four planes in registers, and reuses them for every
// token of the tile: `dot4I8Packed` of four codes and four int8 levels gives
// `Σ code · q` exactly. The `+1` of the codes is removed through the
// activation sums, as on the CPU. The lanes of a row are summed in a fixed
// tree, so a token's result does not depend on the other tokens of its batch.

struct Params {
    rows: u32,
    blocks: u32,
    tokens: u32,
    // vec4<u32> words (16 levels) per token of `act`
    act_stride: u32,
    // per-token stride of the activation scales and offsets in `aux`
    scale_stride: u32,
    // `aux` index of the first offset and of the first level sum
    offsets_at: u32,
    sums_at: u32,
    // weight scale of (row, block) at row * wscale_row + block * wscale_block
    wscale_row: u32,
    wscale_block: u32,
    // 1: one scale per token and matrix, integer row sums (the CPU's arithmetic)
    integer: u32,
};

const CODES: u32 = 0x03030303u;

@group(0) @binding(0) var<storage, read> weights: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> wscales: array<f32>;
@group(0) @binding(2) var<storage, read> act: array<vec4<u32>>;
// activation scales, then offsets (f32 bits), then level sums (i32 bits)
@group(0) @binding(3) var<storage, read> aux: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;

var<workgroup> fpart: array<f32, ROWS * LANES * TILE>;
var<workgroup> ipart: array<i32, ROWS * LANES * TILE>;

@compute @workgroup_size(ROWS * LANES)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let lane = lid % LANES;
    let row = wid.x * ROWS + lid / LANES;
    let first = wid.y * TILE;
    let n = min(TILE, params.tokens - first);
    var facc: array<f32, TILE>;
    var iacc: array<i32, TILE>;
    if row < params.rows {
        for (var b = lane; b < params.blocks; b += LANES) {
            let at = (row * params.blocks + b) * 2u;
            let lo = weights[at];
            let hi = weights[at + 1u];
            // codes[2p + h]: plane p (columns 32p..32p+31) of half h of the block
            var codes: array<vec4<u32>, 8>;
            for (var p = 0u; p < 4u; p++) {
                let shift = vec4<u32>(2u * p);
                codes[2u * p] = (lo >> shift) & vec4<u32>(CODES);
                codes[2u * p + 1u] = (hi >> shift) & vec4<u32>(CODES);
            }
            let ws = wscales[row * params.wscale_row + b * params.wscale_block];
            for (var t = 0u; t < TILE; t++) {
                if t < n {
                    let token = first + t;
                    let base = token * params.act_stride + b * 8u;
                    var s = 0;
                    for (var v = 0u; v < 8u; v++) {
                        let c = codes[v];
                        let x = act[base + v];
                        s += dot4I8Packed(c.x, x.x) + dot4I8Packed(c.y, x.y) + dot4I8Packed(c.z, x.z) + dot4I8Packed(c.w, x.w);
                    }
                    let k = token * params.scale_stride + b;
                    iacc[t] += s;
                    facc[t] += ws * (bitcast<f32>(aux[k]) * f32(s) - bitcast<f32>(aux[params.offsets_at + k]));
                }
            }
        }
    }
    for (var t = 0u; t < TILE; t++) {
        fpart[lid * TILE + t] = facc[t];
        ipart[lid * TILE + t] = iacc[t];
    }
    workgroupBarrier();
    for (var stride = LANES / 2u; stride > 0u; stride /= 2u) {
        if lane < stride {
            for (var t = 0u; t < TILE; t++) {
                fpart[lid * TILE + t] += fpart[(lid + stride) * TILE + t];
                ipart[lid * TILE + t] += ipart[(lid + stride) * TILE + t];
            }
        }
        workgroupBarrier();
    }
    if lane == 0u && row < params.rows {
        for (var t = 0u; t < n; t++) {
            let token = first + t;
            var y = fpart[lid * TILE + t];
            if params.integer != 0u {
                // (Σ code·q − Σ q) · s_x · s_w, in the CPU kernel's order
                let sum = ipart[lid * TILE + t] - bitcast<i32>(aux[params.sums_at + token]);
                y = f32(sum) * bitcast<f32>(aux[token * params.scale_stride]) * wscales[0];
            }
            out[token * params.rows + row] = y;
        }
    }
}

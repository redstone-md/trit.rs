#!/usr/bin/env python3
"""Generates a tiny Kimi-Linear-shaped HF checkpoint fixture and NumPy
reference logits (see tests/kimi_linear_parity.rs). Mirrors `modeling_kimi.py`
of moonshotai/Kimi-Linear-48B-A3B-Instruct together with the FLA kernels it
calls (fla-core `fused_kda_gate`, `fused_recurrent_kda` / `chunk_kda`,
`ShortConvolution`, `FusedRMSNormGated`):

* KDA on the layers listed in `linear_attn_config.kda_layers` (counted from
  ONE, `config.is_kda_layer(i)` tests `i + 1`): separate q/k/v projections,
  each through a causal depthwise conv1d (no bias) + SiLU; the per-channel
  log-decay g = -exp(A_log[h]) * softplus(f_b(f_a(x)) + dt_bias) (one value
  per head and key channel); beta = sigmoid(b_proj(x)); q and k L2-normalised
  (x / sqrt(sum x^2 + 1e-6)) and q scaled by head_dim^-0.5; the delta rule
      S <- diag(exp(g_t)) S;  S <- S + k_t (beta_t (v_t - S^T k_t))^T;  o_t = S^T q_t
  (fla `naive_recurrent_kda`, cross-checked here against `naive_chunk_kda`);
  o = rmsnorm(o) * o_norm.weight * sigmoid(g_b(g_a(x))) per head.
* MLA on the other layers, without q-lora and without any rotary embedding
  (`mla_use_nope`), in the expanded form, softmax scale (nope + rope)^-0.5.
* A dense SwiGLU MLP on the first `first_k_dense_replace` layers, then MoE
  (`block_sparse_moe`): sigmoid router in fp32, experts ranked by
  score + e_score_correction_bias, weighted by the plain scores, renormalised
  and multiplied by routed_scaling_factor, Mixtral-named experts
  (w1 gate, w2 down, w3 up) plus an unweighted shared expert. As DeepSeek-V3,
  vLLM and llama.cpp; the HF remote code adds the bias to the weights too
  (`scores_for_choice += bias` writes through a view of `scores`).

The same weights are also written as `model.gguf` in the layout of llama.cpp's
`kimi-linear` conversion (`conversion/kimi_linear.py`): per-layer
head_count_kv (0 on KDA layers), q/k/v convolutions as [1, C, 1, K], A_log as
-exp(A_log), dt_bias as ssm_dt.bias, stacked experts, kv_b_proj split into a
transposed attn_k_b and attn_v_b; f16 matrices, f32 vectors, norms, router and
convolutions.

Usage: python3 tests/fixtures/gen_kimi_linear_tiny.py
"""
import json, os, struct, sys
import numpy as np

rng = np.random.default_rng(45)
out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "kimi_linear_tiny")

H, INTER, V = 32, 48, 64
NLAYERS = 4
KDA_LAYERS = [1, 2, 4]          # counted from one: layers 0, 1, 3 are KDA, layer 2 is MLA
KH, KD, CONV = 2, 16, 4         # KDA heads, head width, short-convolution kernel
NH, KVLORA, NOPE, RD, VD = 2, 16, 8, 8, 8   # MLA geometry
NEXP, TOPK, EINTER, SHARED = 4, 2, 16, 1
SCALE = 2.446                   # routed_scaling_factor
EPS = 1e-5

def rms_norm(x, w, eps=EPS):
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps) * w

def silu(x):
    return x / (1.0 + np.exp(-x))

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def softplus(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))

def l2_norm(x):
    return x / np.sqrt((x * x).sum(-1, keepdims=True) + 1e-6)

W = {}
def rnd(shape, std=0.05):
    return (rng.standard_normal(shape) * std).astype(np.float32)

W["embed_tokens.weight"] = rnd((V, H), 0.5)
W["lm_head.weight"] = rnd((V, H), 0.2)
for i in range(NLAYERS):
    p = f"layers.{i}."
    W[p + "input_layernorm.weight"] = 1.0 + rnd((H,), 0.1)
    a = p + "self_attn."
    if i + 1 in KDA_LAYERS:
        W[a + "q_proj.weight"] = rnd((KH * KD, H), 0.2)
        W[a + "k_proj.weight"] = rnd((KH * KD, H), 0.2)
        W[a + "v_proj.weight"] = rnd((KH * KD, H), 0.2)
        for c in ("q", "k", "v"):
            W[a + f"{c}_conv1d.weight"] = rnd((KH * KD, 1, CONV), 0.4)
        W[a + "A_log"] = np.log(rng.uniform(1.0, 4.0, (1, 1, KH, 1))).astype(np.float32)
        W[a + "f_a_proj.weight"] = rnd((KD, H), 0.2)
        W[a + "f_b_proj.weight"] = rnd((KH * KD, KD), 0.5)
        W[a + "dt_bias"] = rng.uniform(-4.0, 1.0, (KH * KD,)).astype(np.float32)
        W[a + "b_proj.weight"] = rnd((KH, H), 0.3)
        W[a + "g_a_proj.weight"] = rnd((KD, H), 0.2)
        W[a + "g_b_proj.weight"] = rnd((KH * KD, KD), 0.5)
        W[a + "o_norm.weight"] = 1.0 + rnd((KD,), 0.1)
        W[a + "o_proj.weight"] = rnd((H, KH * KD), 0.2)
    else:
        W[a + "q_proj.weight"] = rnd((NH * (NOPE + RD), H), 0.2)
        W[a + "kv_a_proj_with_mqa.weight"] = rnd((KVLORA + RD, H), 0.2)
        W[a + "kv_a_layernorm.weight"] = 1.0 + rnd((KVLORA,), 0.1)
        W[a + "kv_b_proj.weight"] = rnd((NH * (NOPE + VD), KVLORA), 0.2)
        W[a + "o_proj.weight"] = rnd((H, NH * VD), 0.2)
    W[p + "post_attention_layernorm.weight"] = 1.0 + rnd((H,), 0.1)
    if i == 0:
        W[p + "mlp.gate_proj.weight"] = rnd((INTER, H), 0.1)
        W[p + "mlp.up_proj.weight"] = rnd((INTER, H), 0.1)
        W[p + "mlp.down_proj.weight"] = rnd((H, INTER), 0.1)
    else:
        m = p + "block_sparse_moe."
        W[m + "gate.weight"] = rnd((NEXP, H), 0.3)
        W[m + "gate.e_score_correction_bias"] = rnd((NEXP,), 0.3)
        for e in range(NEXP):
            W[m + f"experts.{e}.w1.weight"] = rnd((EINTER, H), 0.1)
            W[m + f"experts.{e}.w2.weight"] = rnd((H, EINTER), 0.1)
            W[m + f"experts.{e}.w3.weight"] = rnd((EINTER, H), 0.1)
        W[m + "shared_experts.gate_proj.weight"] = rnd((SHARED * EINTER, H), 0.1)
        W[m + "shared_experts.up_proj.weight"] = rnd((SHARED * EINTER, H), 0.1)
        W[m + "shared_experts.down_proj.weight"] = rnd((H, SHARED * EINTER), 0.1)
W["norm.weight"] = 1.0 + rnd((H,), 0.1)
# Every weight lies on the f16 grid, so the f16 matrices of the GGUF copy hold
# exactly the values of the f32 safetensors and both match one reference.
W = {k: v.astype(np.float16).astype(np.float32) for k, v in W.items()}
F = {k: v.astype(np.float64) for k, v in W.items()}   # the reference runs in float64

def short_conv(x, w):
    """Causal depthwise conv1d (nn.Conv1d, padding kernel - 1, oldest tap first) + SiLU; x [T, C], w [C, 1, K]."""
    k = w.shape[-1]
    padded = np.concatenate([np.zeros((k - 1, x.shape[1])), x])
    return silu(sum(padded[j:j + x.shape[0]] * w[:, 0, j] for j in range(k)))

def kda_recurrent(q, k, v, g, beta):
    """fla naive_recurrent_kda after the in-kernel q/k L2 norm; q, k, g [T, H, K], v [T, H, V], beta [T, H]."""
    q, k = l2_norm(q) * q.shape[-1] ** -0.5, l2_norm(k)
    S = np.zeros((q.shape[1], q.shape[2], v.shape[2]))
    o = np.zeros_like(v)
    for t in range(q.shape[0]):
        S = S * np.exp(g[t])[..., None]
        S = S + np.einsum("hk,hv->hkv", beta[t][:, None] * k[t], v[t] - np.einsum("hk,hkv->hv", k[t], S))
        o[t] = np.einsum("hk,hkv->hv", q[t], S)
    return o

def kda_chunk(q, k, v, g, beta, bt=8):
    """fla naive_chunk_kda (WY representation per chunk of `bt` positions): the same outputs."""
    t_len, heads, kd = q.shape
    nt = t_len // bt
    q, k = l2_norm(q) * kd ** -0.5, l2_norm(k)
    q, k, v, g = (x.reshape(nt, bt, heads, -1).transpose(2, 0, 1, 3) for x in (q, k, v, g))
    beta = beta.reshape(nt, bt, heads).transpose(2, 0, 1)
    g = g.cumsum(-2)
    A = np.zeros(g.shape[:-1] + (bt,))
    for i in range(bt):
        A[..., i] = np.einsum("...cd,...d->...c", k * np.exp(g - g[..., i:i + 1, :]), k[..., i, :])
    A = -np.where(np.triu(np.ones((bt, bt), bool)), 0.0, A * beta[..., None])
    for i in range(1, bt):
        A[..., i, :i] = A[..., i, :i] + (A[..., i, :, None] * A[..., :, :i]).sum(-2)
    A = (A + np.eye(bt)) * beta[..., None, :]
    w, u = A @ (np.exp(g) * k), A @ v
    S = np.zeros((heads, kd, v.shape[-1]))
    o = np.zeros_like(v)
    upper = np.triu(np.ones((bt, bt), bool), 1)
    for n in range(nt):
        qn, kn, un, gn, wn = q[:, n], k[:, n], u[:, n], g[:, n], w[:, n]
        Aqk = np.zeros((heads, bt, bt))
        for j in range(bt):
            Aqk[..., j] = np.einsum("hcd,hd->hc", qn * np.exp(gn - gn[:, j:j + 1, :]), kn[:, j])
        Aqk = np.where(upper, 0.0, Aqk)
        vn = un - wn @ S
        o[:, n] = (qn * np.exp(gn)) @ S + Aqk @ vn
        S = S * np.exp(gn[:, -1])[..., None]
        S = S + (np.exp(gn[:, -1:] - gn) * kn).transpose(0, 2, 1) @ vn
    return o.transpose(1, 2, 0, 3).reshape(t_len, heads, -1)

def kda(x, i, chunked=False):
    a = f"layers.{i}.self_attn."
    t_len = x.shape[0]
    q, k, v = (short_conv(x @ F[a + f"{c}_proj.weight"].T, F[a + f"{c}_conv1d.weight"]) for c in ("q", "k", "v"))
    f = (x @ F[a + "f_a_proj.weight"].T) @ F[a + "f_b_proj.weight"].T
    g = -np.exp(F[a + "A_log"].reshape(KH, 1)) * softplus(f.reshape(t_len, KH, KD) + F[a + "dt_bias"].reshape(KH, KD))
    beta = sigmoid(x @ F[a + "b_proj.weight"].T)
    q, k, v = (y.reshape(t_len, KH, KD) for y in (q, k, v))
    o = (kda_chunk if chunked else kda_recurrent)(q, k, v, g, beta)
    gate = ((x @ F[a + "g_a_proj.weight"].T) @ F[a + "g_b_proj.weight"].T).reshape(t_len, KH, KD)
    o = rms_norm(o, F[a + "o_norm.weight"]) * sigmoid(gate)
    return o.reshape(t_len, KH * KD) @ F[a + "o_proj.weight"].T

def mla_nope(x, i):
    """Expanded MLA without q-lora and without rotation (mla_use_nope)."""
    a = f"layers.{i}.self_attn."
    t_len = x.shape[0]
    q = (x @ F[a + "q_proj.weight"].T).reshape(t_len, NH, NOPE + RD)
    compressed = x @ F[a + "kv_a_proj_with_mqa.weight"].T
    c_kv, k_rot = rms_norm(compressed[:, :KVLORA], F[a + "kv_a_layernorm.weight"]), compressed[:, KVLORA:]
    kvb = (c_kv @ F[a + "kv_b_proj.weight"].T).reshape(t_len, NH, NOPE + VD)
    key = np.concatenate([kvb[..., :NOPE], np.broadcast_to(k_rot[:, None, :], (t_len, NH, RD))], -1)
    value = kvb[..., NOPE:]
    out = np.zeros((t_len, NH, VD))
    causal = np.arange(t_len)[None, :] <= np.arange(t_len)[:, None]
    for h in range(NH):
        scores = np.where(causal, q[:, h] @ key[:, h].T * (NOPE + RD) ** -0.5, -np.inf)
        probs = np.exp(scores - scores.max(-1, keepdims=True))
        out[:, h] = probs / probs.sum(-1, keepdims=True) @ value[:, h]
    return out.reshape(t_len, NH * VD) @ F[a + "o_proj.weight"].T

def swiglu(x, gate, up, down):
    return (silu(x @ gate.T) * (x @ up.T)) @ down.T

def moe(x, i):
    m = f"layers.{i}.block_sparse_moe."
    scores = sigmoid(x @ F[m + "gate.weight"].T)
    ranked = scores + F[m + "gate.e_score_correction_bias"]
    out = np.zeros_like(x)
    for row in range(x.shape[0]):
        sel = np.argsort(-ranked[row], kind="stable")[:TOPK]
        weights = scores[row][sel] / (scores[row][sel].sum() + 1e-20) * SCALE
        for wgt, e in zip(weights, sel):
            out[row] += wgt * swiglu(x[row], F[m + f"experts.{e}.w1.weight"], F[m + f"experts.{e}.w3.weight"],
                                     F[m + f"experts.{e}.w2.weight"])
    s = m + "shared_experts."
    return out + swiglu(x, F[s + "gate_proj.weight"], F[s + "up_proj.weight"], F[s + "down_proj.weight"])

def forward(tokens, chunked=False):
    x = F["embed_tokens.weight"][tokens]
    for i in range(NLAYERS):
        p = f"layers.{i}."
        h = rms_norm(x, F[p + "input_layernorm.weight"])
        x = x + (kda(h, i, chunked) if i + 1 in KDA_LAYERS else mla_nope(h, i))
        h = rms_norm(x, F[p + "post_attention_layernorm.weight"])
        mlp = p + "mlp."
        x = x + (swiglu(h, F[mlp + "gate_proj.weight"], F[mlp + "up_proj.weight"], F[mlp + "down_proj.weight"]) if i == 0 else moe(h, i))
    return rms_norm(x, F["norm.weight"]) @ F["lm_head.weight"].T

# Kept in sync with TOKENS in tests/kimi_linear_parity.rs.
tokens = np.array([1, 5, 9, 2, 7, 3, 60, 11, 42, 8, 33, 19, 4, 27, 50, 6, 13, 38, 21, 0, 63, 17, 29, 44])
logits = forward(tokens)
chunked = forward(tokens, chunked=True)
assert np.abs(logits - chunked).max() < 1e-9, "recurrent and chunked KDA disagree"

os.makedirs(out_dir, exist_ok=True)
config = {
    "architectures": ["KimiLinearForCausalLM"],
    "model_type": "kimi_linear",
    "hidden_size": H, "intermediate_size": INTER, "num_hidden_layers": NLAYERS,
    "num_attention_heads": NH, "num_key_value_heads": NH, "head_dim": H // NH,
    "vocab_size": V, "model_max_length": 1048576, "hidden_act": "silu",
    "rms_norm_eps": EPS, "rope_theta": 10000.0, "rope_scaling": None, "tie_word_embeddings": False,
    "q_lora_rank": None, "kv_lora_rank": KVLORA, "qk_nope_head_dim": NOPE, "qk_rope_head_dim": RD,
    "v_head_dim": VD, "mla_use_nope": True,
    "linear_attn_config": {
        "full_attn_layers": [l for l in range(1, NLAYERS + 1) if l not in KDA_LAYERS],
        "kda_layers": KDA_LAYERS, "head_dim": KD, "num_heads": KH, "short_conv_kernel_size": CONV,
    },
    "num_experts": NEXP, "num_experts_per_token": TOPK, "moe_intermediate_size": EINTER,
    "num_shared_experts": SHARED, "moe_renormalize": True, "moe_router_activation_func": "sigmoid",
    "routed_scaling_factor": SCALE, "first_k_dense_replace": 1, "moe_layer_freq": 1,
    "use_grouped_topk": True, "num_expert_group": 1, "topk_group": 1, "num_nextn_predict_layers": 0,
}
json.dump(config, open(f"{out_dir}/config.json", "w"), indent=1)

header, offset, blob = {}, 0, b""
for name, arr in W.items():
    data = arr.tobytes()
    hf_name = name if name.startswith("lm_head") else f"model.{name}"
    header[hf_name] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [offset, offset + len(data)]}
    offset += len(data)
    blob += data
hj = json.dumps(header).encode()
with open(f"{out_dir}/model.safetensors", "wb") as f:
    f.write(struct.pack("<Q", len(hj)))
    f.write(hj)
    f.write(blob)

def gguf_tensors():
    """(name, array) pairs as llama.cpp's kimi-linear conversion writes them."""
    yield "token_embd.weight", W["embed_tokens.weight"]
    yield "output_norm.weight", W["norm.weight"]
    yield "output.weight", W["lm_head.weight"]
    for i in range(NLAYERS):
        p, b = f"layers.{i}.", f"blk.{i}."
        a = p + "self_attn."
        yield b + "attn_norm.weight", W[p + "input_layernorm.weight"]
        yield b + "ffn_norm.weight", W[p + "post_attention_layernorm.weight"]
        yield b + "attn_q.weight", W[a + "q_proj.weight"]
        yield b + "attn_output.weight", W[a + "o_proj.weight"]
        if i + 1 in KDA_LAYERS:
            for c in ("q", "k", "v"):
                conv = W[a + f"{c}_conv1d.weight"]
                yield b + f"ssm_conv1d_{c}.weight", conv.reshape(1, conv.shape[0], 1, CONV)
            yield b + "attn_k.weight", W[a + "k_proj.weight"]
            yield b + "attn_v.weight", W[a + "v_proj.weight"]
            for hf, gg in (("f_a_proj", "ssm_f_a"), ("f_b_proj", "ssm_f_b"), ("b_proj", "ssm_beta"),
                           ("g_a_proj", "ssm_g_a"), ("g_b_proj", "ssm_g_b"), ("o_norm", "ssm_norm")):
                yield b + gg + ".weight", W[a + hf + ".weight"]
            yield b + "ssm_a", -np.exp(W[a + "A_log"])
            yield b + "ssm_dt.bias", W[a + "dt_bias"]
        else:
            yield b + "attn_kv_a_mqa.weight", W[a + "kv_a_proj_with_mqa.weight"]
            yield b + "attn_kv_a_norm.weight", W[a + "kv_a_layernorm.weight"]
            kv_b = W[a + "kv_b_proj.weight"].reshape(NH, NOPE + VD, KVLORA)
            yield b + "attn_k_b.weight", kv_b[:, :NOPE].transpose(0, 2, 1)
            yield b + "attn_v_b.weight", kv_b[:, NOPE:]
        if i == 0:
            for part in ("gate", "up", "down"):
                yield b + f"ffn_{part}.weight", W[p + f"mlp.{part}_proj.weight"]
        else:
            m = p + "block_sparse_moe."
            yield b + "ffn_gate_inp.weight", W[m + "gate.weight"]
            yield b + "exp_probs_b.bias", W[m + "gate.e_score_correction_bias"]
            for wid, part in (("w1", "gate"), ("w2", "down"), ("w3", "up")):
                yield b + f"ffn_{part}_exps.weight", np.stack([W[m + f"experts.{e}.{wid}.weight"] for e in range(NEXP)])
                yield b + f"ffn_{part}_shexp.weight", W[m + f"shared_experts.{part}_proj.weight"]

def write_gguf(path):
    """GGUF v3: metadata, tensor infos (dims reversed), 32-byte aligned data."""
    def text(x):
        return struct.pack("<Q", len(x)) + x.encode()
    u32, f32, string, array = 4, 6, 8, 9
    arch = "kimi-linear"
    kv = [("general.architecture", string, arch)] + [(f"{arch}.{k}", t, v) for k, t, v in [
        ("block_count", u32, NLAYERS), ("context_length", u32, 1048576), ("embedding_length", u32, H),
        ("feed_forward_length", u32, INTER), ("attention.head_count", u32, NH),
        ("attention.head_count_kv", array, [0 if l + 1 in KDA_LAYERS else 1 for l in range(NLAYERS)]),
        ("rope.freq_base", f32, 10000.0), ("attention.layer_norm_rms_epsilon", f32, EPS),
        ("expert_count", u32, NEXP), ("expert_used_count", u32, TOPK), ("expert_gating_func", u32, 2),
        ("vocab_size", u32, V), ("ssm.conv_kernel", u32, CONV), ("kda.head_dim", u32, KD),
        ("attention.kv_lora_rank", u32, KVLORA), ("rope.dimension_count", u32, RD),
        ("attention.key_length", u32, KVLORA + RD), ("attention.key_length_mla", u32, NOPE + RD),
        ("attention.value_length_mla", u32, VD), ("expert_feed_forward_length", u32, EINTER),
        ("expert_shared_count", u32, SHARED), ("leading_dense_block_count", u32, 1),
        ("expert_weights_scale", f32, SCALE),
    ]]
    tensors = []
    for name, arr in gguf_tensors():
        # f32: vectors, norms, the router, the convolutions, ssm_a (no .weight suffix).
        keep = arr.ndim <= 1 or name.endswith(("_norm.weight", "ffn_gate_inp.weight")) or "ssm_conv1d" in name or not name.endswith(".weight")
        tensors.append((name, np.ascontiguousarray(arr, np.float32 if keep else np.float16)))
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for key, ty, val in kv:
        out += text(key) + struct.pack("<I", ty)
        if ty == string:
            out += text(val)
        elif ty == array:
            out += struct.pack("<IQ", u32, len(val)) + struct.pack(f"<{len(val)}I", *val)
        else:
            out += struct.pack("<I" if ty == u32 else "<f", val)
    offset, data = 0, b""
    for name, arr in tensors:
        out += text(name) + struct.pack("<I", arr.ndim) + struct.pack(f"<{arr.ndim}Q", *reversed(arr.shape))
        out += struct.pack("<IQ", 0 if arr.dtype == np.float32 else 1, offset)
        padded = arr.tobytes() + b"\0" * (-arr.nbytes % 32)
        data, offset = data + padded, offset + len(padded)
    out += b"\0" * (-len(out) % 32)
    with open(path, "wb") as f:
        f.write(out + data)

write_gguf(f"{out_dir}/model.gguf")
np.save(f"{out_dir}/ref_logits.npy", logits.astype(np.float32))
print("fixture written:", out_dir, "| checksum", float(logits.sum()))

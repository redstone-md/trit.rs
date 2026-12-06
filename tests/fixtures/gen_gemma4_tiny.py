#!/usr/bin/env python3
"""Generates the tiny Gemma-4-shaped HF checkpoint fixture and the NumPy
reference logits (see tests/gemma4_parity.rs). Requires only numpy.

Usage: python3 tests/fixtures/gen_gemma4_tiny.py
"""

import json, os, struct, sys
import numpy as np

rng = np.random.default_rng(42)
out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "gemma4tiny")

# Tiny but shape-heterogeneous: hidden 64, sliding head_dim 16 (rope theta 1e4,
# full rotary), global head_dim 32 (proportional rope theta 1e6, factor 0.25).
H, INTER, V = 64, 128, 96
NH, HD_S, HD_G = 4, 16, 32
KV_S, KV_G = 2, 1
NLAYERS = 4           # layers 1 and 3 are full_attention (interval 2)
EPS = 1e-6
WINDOW = 8            # sliding window (HF semantics: self + W-1 back)
SOFTCAP = 30.0
THETA_S, THETA_G, FRAC = 1e4, 1e6, 0.25

def rms_norm(x, w, eps=EPS):
    return x * (1.0 / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps)) * w

def rms_norm_unit(x, eps=EPS):
    return x * (1.0 / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps))

def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))

def rotate_half_rope(x, pos, theta, head_dim):
    """neox-style rotate-half rope over the full head; x [T, nh, hd]."""
    half = head_dim // 2
    freq = 1.0 / (theta ** (np.arange(half, dtype=np.float64) * 2.0 / head_dim))
    ang = pos[:, None].astype(np.float64) * freq[None, :]      # [T, half]
    cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    x1, x2 = x[..., :half], x[..., half:2 * half]
    r1 = x1 * cos[:, None, :] - x2 * sin[:, None, :]
    r2 = x2 * cos[:, None, :] + x1 * sin[:, None, :]
    out = x.copy()
    out[..., :half] = r1
    out[..., half:2 * half] = r2
    return out

def proportional_rope(x, pos, theta, head_dim, factor):
    """Gemma 4 global layers: leading int(factor*hd/2) slots rotate with the
    full-width spectrum, the rest passthrough (zero frequency)."""
    half = head_dim // 2
    rotated = int(factor * head_dim / 2)
    freq = np.zeros(half, dtype=np.float64)
    freq[:rotated] = 1.0 / (theta ** (np.arange(rotated, dtype=np.float64) * 2.0 / head_dim))
    ang = pos[:, None].astype(np.float64) * freq[None, :]
    cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    x1, x2 = x[..., :half], x[..., half:2 * half]
    r1 = x1 * cos[:, None, :] - x2 * sin[:, None, :]
    r2 = x2 * cos[:, None, :] + x1 * sin[:, None, :]
    out = x.copy()
    out[..., :half] = r1
    out[..., half:2 * half] = r2
    return out

# ---- weights ----
W = {}
def rnd(shape, std=0.05):
    return (rng.standard_normal(shape) * std).astype(np.float32)

W["embed_tokens.weight"] = rnd((V, H))
for i in range(NLAYERS):
    full = i % 2 == 1
    hd, kv = (HD_G, KV_G) if full else (HD_S, KV_S)
    p = f"layers.{i}."
    W[p + "input_layernorm.weight"] = (1.0 + rnd((H,), 0.1)).astype(np.float32)
    W[p + "self_attn.q_proj.weight"] = rnd((NH * hd, H))
    W[p + "self_attn.k_proj.weight"] = rnd((kv * hd, H))
    if not full:
        W[p + "self_attn.v_proj.weight"] = rnd((kv * hd, H))
    W[p + "self_attn.o_proj.weight"] = rnd((H, NH * hd))
    W[p + "self_attn.q_norm.weight"] = (1.0 + rnd((hd,), 0.1)).astype(np.float32)
    W[p + "self_attn.k_norm.weight"] = (1.0 + rnd((hd,), 0.1)).astype(np.float32)
    W[p + "post_attention_layernorm.weight"] = (1.0 + rnd((H,), 0.1)).astype(np.float32)
    W[p + "pre_feedforward_layernorm.weight"] = (1.0 + rnd((H,), 0.1)).astype(np.float32)
    W[p + "post_feedforward_layernorm.weight"] = (1.0 + rnd((H,), 0.1)).astype(np.float32)
    W[p + "mlp.gate_proj.weight"] = rnd((INTER, H))
    W[p + "mlp.up_proj.weight"] = rnd((INTER, H))
    W[p + "mlp.down_proj.weight"] = rnd((H, INTER))
    # trained residual scalar — deliberately far from 1.0 (real range 0.02-0.9)
    W[p + "layer_scalar"] = np.array([0.35 + 0.2 * i], dtype=np.float32)
W["norm.weight"] = (1.0 + rnd((H,), 0.1)).astype(np.float32)

# ---- reference forward (exactly modeling_gemma4.py) ----
tokens = np.array([1, 5, 9, 2, 7, 3], dtype=np.int64)
T = len(tokens)
pos = np.arange(T)
x = W["embed_tokens.weight"][tokens] * np.sqrt(H)     # scaled embedding
x = x[None, :, :]                                     # [1, T, H]

def attention(x, i):
    full = i % 2 == 1
    hd, kv = (HD_G, KV_G) if full else (HD_S, KV_S)
    p = f"layers.{i}.self_attn."
    Tcur = x.shape[1]
    q = (x @ W[p + "q_proj.weight"].T).reshape(1, Tcur, NH, hd)
    k = (x @ W[p + "k_proj.weight"].T).reshape(1, Tcur, kv, hd)
    v = k.copy() if full else (x @ W[p + "v_proj.weight"].T).reshape(1, Tcur, kv, hd)
    q = rms_norm(q, W[p + "q_norm.weight"])
    k = rms_norm(k, W[p + "k_norm.weight"])
    if full:
        q = proportional_rope(q, pos, THETA_G, hd, FRAC)
        k = proportional_rope(k, pos, THETA_G, hd, FRAC)
    else:
        q = rotate_half_rope(q, pos, THETA_S, hd)
        k = rotate_half_rope(k, pos, THETA_S, hd)
    v = rms_norm_unit(v)                              # weightless v_norm, pre-cache
    # GQA expand
    rep = NH // kv
    kh = np.repeat(k.transpose(0, 2, 1, 3), rep, axis=1)   # [1, NH, T, hd]
    vh = np.repeat(v.transpose(0, 2, 1, 3), rep, axis=1)
    qh = q.transpose(0, 2, 1, 3)
    scores = np.einsum("bhqd,bhkd->bhqk", qh, kh) * 1.0    # scaling = 1.0
    # mask: causal AND sliding (keys in (q-W, q]) on sliding layers
    qi = np.arange(Tcur)[:, None]; ki = np.arange(Tcur)[None, :]
    mask = ki <= qi
    if not full:
        mask &= ki > qi - WINDOW
    scores = np.where(mask[None, None, :, :], scores, -np.inf)
    probs = np.exp(scores - scores.max(-1, keepdims=True))
    probs = probs / probs.sum(-1, keepdims=True)
    out = np.einsum("bhqk,bhkd->bhqd", probs, vh)
    out = out.transpose(0, 2, 1, 3).reshape(1, Tcur, NH * hd)
    return out @ W[p + "o_proj.weight"].T

for i in range(NLAYERS):
    p = f"layers.{i}."
    h = rms_norm(x, W[p + "input_layernorm.weight"])
    h = attention(h, i)
    h = rms_norm(h, W[p + "post_attention_layernorm.weight"])
    x = x + h
    h = rms_norm(x, W[p + "pre_feedforward_layernorm.weight"])
    g = gelu_tanh(h @ W[p + "mlp.gate_proj.weight"].T) * (h @ W[p + "mlp.up_proj.weight"].T)
    h = g @ W[p + "mlp.down_proj.weight"].T
    h = rms_norm(h, W[p + "post_feedforward_layernorm.weight"])
    x = x + h
    x = x * W[p + "layer_scalar"]                     # whole stream scaled

x = rms_norm(x, W["norm.weight"])
logits = x @ W["embed_tokens.weight"].T               # tied embeddings
logits = SOFTCAP * np.tanh(logits / SOFTCAP)          # final softcap

# ---- write HF-layout checkpoint ----
os.makedirs(out_dir, exist_ok=True)
layer_types = ["sliding_attention" if i % 2 == 0 else "full_attention" for i in range(NLAYERS)]
config = {
    "architectures": ["Gemma4ForConditionalGeneration"],
    "model_type": "gemma4",
    "text_config": {
        "model_type": "gemma4_text",
        "hidden_size": H, "intermediate_size": INTER, "num_hidden_layers": NLAYERS,
        "num_attention_heads": NH, "num_key_value_heads": KV_S, "num_global_key_value_heads": KV_G,
        "head_dim": HD_S, "global_head_dim": HD_G, "vocab_size": V,
        "max_position_embeddings": 512, "rms_norm_eps": EPS,
        "hidden_activation": "gelu_pytorch_tanh", "final_logit_softcapping": SOFTCAP,
        "attention_k_eq_v": True, "tie_word_embeddings": True,
        "attention_bias": False,
        "sliding_window": WINDOW, "layer_types": layer_types,
        "rope_parameters": {
            "full_attention": {"partial_rotary_factor": FRAC, "rope_theta": THETA_G, "rope_type": "proportional"},
            "sliding_attention": {"rope_theta": THETA_S, "rope_type": "default"},
        },
    },
}
json.dump(config, open(f"{out_dir}/config.json", "w"), indent=1)

# safetensors: 8-byte little-endian header len + JSON + raw bf16/f32 data
tensors = {}
for name, arr in W.items():
    tensors[f"model.language_model.{name}"] = arr
header = {}
offset = 0
blob = b""
for name, arr in tensors.items():
    data = arr.astype(np.float32).tobytes()
    header[name] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [offset, offset + len(data)]}
    offset += len(data)
    blob += data
hj = json.dumps(header).encode()
with open(f"{out_dir}/model.safetensors", "wb") as f:
    f.write(struct.pack("<Q", len(hj)))
    f.write(hj)
    f.write(blob)

np.save(f"{out_dir}/ref_logits.npy", logits[0].astype(np.float32))
np.save(f"{out_dir}/ref_tokens.npy", tokens)
print("fixture written:", out_dir, "| logits shape", logits.shape, "| checksum", float(logits.sum()))

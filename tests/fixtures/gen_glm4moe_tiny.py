#!/usr/bin/env python3
"""Generates a tiny GLM-4.x-MoE-shaped HF checkpoint fixture and NumPy
reference logits (see tests/glm4moe_parity.rs). Mirrors the GLM-4.5/4.6/4.7
math: sigmoid routing in fp32 with selection-only correction bias, weights
normalized then scaled by routed_scaling_factor, an unweighted shared expert,
dense first layers, q/k/v attention biases, partial rotary, per-head qk-norm.

Usage: python3 tests/fixtures/gen_glm4moe_tiny.py
"""
import json, os, struct, sys
import numpy as np

rng = np.random.default_rng(43)
out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "glm4moe_tiny")

H, INTER, V = 64, 96, 80
NH, KV, HD = 4, 2, 16
NLAYERS = 3             # layer 0 dense, 1-2 MoE
EPS = 1e-6
NEXP, TOPK = 4, 2
EINTER, SHARED = 24, 24
SCALE = 2.5             # routed_scaling_factor
ROT_FRAC, THETA = 0.5, 1e6
BIAS = 0.07             # attention bias magnitude scale

def rms_norm(x, w, eps=EPS):
    return x * (1.0 / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps)) * w

def silu(x):
    return x / (1.0 + np.exp(-x))

def rope(x, pos, theta, head_dim, frac):
    half = int(head_dim * frac) // 2
    freq = 1.0 / (theta ** (np.arange(half, dtype=np.float64) * 2.0 / (head_dim * frac)))
    ang = pos[:, None].astype(np.float64) * freq[None, :]
    cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    x1, x2 = x[..., :half], x[..., half:2 * half]
    out = x.copy()
    out[..., :half] = x1 * cos[:, None, :] - x2 * sin[:, None, :]
    out[..., half:2 * half] = x2 * cos[:, None, :] + x1 * sin[:, None, :]
    return out

W = {}
def rnd(shape, std=0.05):
    return (rng.standard_normal(shape) * std).astype(np.float32)

W["embed_tokens.weight"] = rnd((V, H))
W["lm_head.weight"] = rnd((V, H))
for i in range(NLAYERS):
    p = f"layers.{i}."
    W[p + "input_layernorm.weight"] = 1.0 + rnd((H,), 0.1)
    W[p + "self_attn.q_proj.weight"] = rnd((NH * HD, H))
    W[p + "self_attn.k_proj.weight"] = rnd((KV * HD, H))
    W[p + "self_attn.v_proj.weight"] = rnd((KV * HD, H))
    W[p + "self_attn.o_proj.weight"] = rnd((H, NH * HD))
    W[p + "self_attn.q_proj.bias"] = rnd((NH * HD,), BIAS)
    W[p + "self_attn.k_proj.bias"] = rnd((KV * HD,), BIAS)
    W[p + "self_attn.v_proj.bias"] = rnd((KV * HD,), BIAS)
    W[p + "self_attn.q_norm.weight"] = 1.0 + rnd((HD,), 0.1)
    W[p + "self_attn.k_norm.weight"] = 1.0 + rnd((HD,), 0.1)
    W[p + "post_attention_layernorm.weight"] = 1.0 + rnd((H,), 0.1)
    if i == 0:
        # dense first layer: full-width MLP
        W[p + "mlp.gate_proj.weight"] = rnd((INTER, H))
        W[p + "mlp.up_proj.weight"] = rnd((INTER, H))
        W[p + "mlp.down_proj.weight"] = rnd((H, INTER))
    else:
        W[p + "mlp.gate.weight"] = rnd((NEXP, H), 0.15)
        W[p + "mlp.gate.e_score_correction_bias"] = rnd((NEXP,), 0.3)
        for e in range(NEXP):
            W[p + f"mlp.experts.{e}.gate_proj.weight"] = rnd((EINTER, H))
            W[p + f"mlp.experts.{e}.up_proj.weight"] = rnd((EINTER, H))
            W[p + f"mlp.experts.{e}.down_proj.weight"] = rnd((H, EINTER))
        W[p + "mlp.shared_experts.gate_proj.weight"] = rnd((SHARED, H))
        W[p + "mlp.shared_experts.up_proj.weight"] = rnd((SHARED, H))
        W[p + "mlp.shared_experts.down_proj.weight"] = rnd((H, SHARED))
W["norm.weight"] = 1.0 + rnd((H,), 0.1)
W = {k: v.astype(np.float32) for k, v in W.items()}

tokens = np.array([1, 5, 9, 2, 7, 3], dtype=np.int64)
T = len(tokens)
pos = np.arange(T)
x = W["embed_tokens.weight"][tokens][None, :, :].copy()

def swiglu(h, gate_w, up_w, down_w):
    return (silu(h @ gate_w.T) * (h @ up_w.T)) @ down_w.T

def attention(x, i):
    p = f"layers.{i}.self_attn."
    Tcur = x.shape[1]
    q = (x @ W[p + "q_proj.weight"].T + W[p + "q_proj.bias"]).reshape(1, Tcur, NH, HD)
    k = (x @ W[p + "k_proj.weight"].T + W[p + "k_proj.bias"]).reshape(1, Tcur, KV, HD)
    v = (x @ W[p + "v_proj.weight"].T + W[p + "v_proj.bias"]).reshape(1, Tcur, KV, HD)
    q = rms_norm(q, W[p + "q_norm.weight"])
    k = rms_norm(k, W[p + "k_norm.weight"])
    q = rope(q, pos, THETA, HD, ROT_FRAC)
    k = rope(k, pos, THETA, HD, ROT_FRAC)
    rep = NH // KV
    kh = np.repeat(k.transpose(0, 2, 1, 3), rep, axis=1)
    vh = np.repeat(v.transpose(0, 2, 1, 3), rep, axis=1)
    qh = q.transpose(0, 2, 1, 3)
    scores = np.einsum("bhqd,bhkd->bhqk", qh, kh) / np.sqrt(HD)
    qi = np.arange(Tcur)[:, None]; ki = np.arange(Tcur)[None, :]
    scores = np.where((ki <= qi)[None, None, :, :], scores, -np.inf)
    probs = np.exp(scores - scores.max(-1, keepdims=True))
    probs = probs / probs.sum(-1, keepdims=True)
    out = np.einsum("bhqk,bhkd->bhqd", probs, vh)
    out = out.transpose(0, 2, 1, 3).reshape(1, Tcur, NH * HD)
    return out @ W[p + "o_proj.weight"].T

N_GROUP = 1
TOPK_GROUP = 0

def moe(h, i):
    """h [1,T,H]; sigmoid routing fp32, bias for selection only."""
    p = f"layers.{i}.mlp."
    flat = h.reshape(-1, H)
    logits = flat @ W[p + "gate.weight"].T                       # fp32
    scores = 1.0 / (1.0 + np.exp(-logits))
    ranked = scores + W[p + "gate.e_score_correction_bias"]
    out = np.zeros_like(flat)
    for row in range(flat.shape[0]):
        order = np.argsort(-ranked[row], kind="stable")
        if N_GROUP > 1:
            per = NEXP // N_GROUP
            gscores = []
            for g in range(N_GROUP):
                es = sorted((ranked[row][g * per + k] for k in range(per)), reverse=True)
                gscores.append(es[0] + es[1])
            gorder = np.argsort(-np.array(gscores), kind="stable")
            allowed = set(gorder[:TOPK_GROUP].tolist())
            order = np.array([e for e in order if (e // per) in allowed])
        sel = order[:TOPK]
        ws = scores[row][sel]
        ws = ws / (ws.sum() + 1e-20) * SCALE                     # normalize then scale
        for j, e in enumerate(sel):
            out[row] += ws[j] * swiglu(flat[row:row + 1], W[p + f"experts.{e}.gate_proj.weight"],
                                       W[p + f"experts.{e}.up_proj.weight"], W[p + f"experts.{e}.down_proj.weight"])[0]
    out += swiglu(flat, W[p + "shared_experts.gate_proj.weight"], W[p + "shared_experts.up_proj.weight"],
                  W[p + "shared_experts.down_proj.weight"])
    return out.reshape(h.shape)

for i in range(NLAYERS):
    p = f"layers.{i}."
    x = x + attention(rms_norm(x, W[p + "input_layernorm.weight"]), i)
    h = rms_norm(x, W[p + "post_attention_layernorm.weight"])
    x = x + (swiglu(h, W[p + "mlp.gate_proj.weight"], W[p + "mlp.up_proj.weight"], W[p + "mlp.down_proj.weight"])
             if i == 0 else moe(h, i))

x = rms_norm(x, W["norm.weight"])
logits = x @ W["lm_head.weight"].T

os.makedirs(out_dir, exist_ok=True)
layer_types = ["full_attention"] * NLAYERS
config = {
    "architectures": ["Glm4MoeForCausalLM"],
    "model_type": "glm4_moe",
    "hidden_size": H, "intermediate_size": INTER, "num_hidden_layers": NLAYERS,
    "num_attention_heads": NH, "num_key_value_heads": KV, "head_dim": HD,
    "vocab_size": V, "max_position_embeddings": 512,
    "rms_norm_eps": EPS, "attention_bias": True, "use_qk_norm": True,
    "partial_rotary_factor": ROT_FRAC, "rope_theta": THETA,
    "num_experts": NEXP, "num_experts_per_tok": TOPK, "moe_intermediate_size": EINTER,
    "n_shared_experts": 1, "first_k_dense_replace": 1, "scoring_func": "sigmoid",
    "norm_topk_prob": True, "routed_scaling_factor": SCALE,
}
json.dump(config, open(f"{out_dir}/config.json", "w"), indent=1)

header, offset, blob = {}, 0, b""
for name, arr in W.items():
    data = arr.astype(np.float32).tobytes()
    # lm_head is a sibling of the transformer model in HF checkpoints, not a child.
    hf_name = name if name.startswith("lm_head") else f"model.{name}"
    header[hf_name] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [offset, offset + len(data)]}
    offset += len(data)
    blob += data
hj = json.dumps(header).encode()
with open(f"{out_dir}/model.safetensors", "wb") as f:
    f.write(struct.pack("<Q", len(hj)))
    f.write(hj)
    f.write(blob)
np.save(f"{out_dir}/ref_logits.npy", logits[0].astype(np.float32))
print("fixture written:", out_dir, "| checksum", float(logits.sum()))


# ── group-routing variant (DeepSeek-V3/GLM-5): same weights, n_group=2/topk_group=1 ──
N_GROUP = 2
TOPK_GROUP = 1
xg = W["embed_tokens.weight"][tokens][None, :, :].astype(np.float32)
for i in range(NLAYERS):
    p = f"layers.{i}."
    xg = xg + attention(rms_norm(xg, W[p + "input_layernorm.weight"]), i)
    h = rms_norm(xg, W[p + "post_attention_layernorm.weight"])
    xg = xg + (swiglu(h, W[p + "mlp.gate_proj.weight"], W[p + "mlp.up_proj.weight"], W[p + "mlp.down_proj.weight"])
               if i == 0 else moe(h, i))
xg = rms_norm(xg, W["norm.weight"])
logits_g = xg @ W["lm_head.weight"].T

gdir = out_dir + "_groups"
os.makedirs(gdir, exist_ok=True)
config_g = dict(config)
config_g["n_group"] = 2
config_g["topk_group"] = 1
json.dump(config_g, open(f"{gdir}/config.json", "w"), indent=1)
import shutil
shutil.copy(f"{out_dir}/model.safetensors", f"{gdir}/model.safetensors")
np.save(f"{gdir}/ref_logits.npy", logits_g[0].astype(np.float32))
print("groups fixture written:", gdir, "| checksum", float(logits_g.sum()))

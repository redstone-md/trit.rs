#!/usr/bin/env python3
"""Generates a tiny MLA (DeepSeek/GLM-style multi-head latent attention) HF
checkpoint fixture and NumPy reference logits in the EXPANDED form (as in
modeling_glm_moe_dsa.py). trit implements the absorbed form, which is exact
by associativity — the logits must match bit-closely regardless.

Usage: python3 tests/fixtures/gen_mla_tiny.py
"""
import json, os, struct, sys
import numpy as np

rng = np.random.default_rng(44)
out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "mla_tiny")

H, INTER, V = 64, 96, 80
NH = 4
QLORA, KVLORA, NOPE, RD, VD = 32, 24, 8, 8, 12   # tiny MLA geometry
EPS = 1e-6
THETA = 1e6
NLAYERS = 2

def rms_norm(x, w, eps=EPS):
    return x * (1.0 / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps)) * w

def silu(x):
    return x / (1.0 + np.exp(-x))

def yarn_freqs(half, dim, theta, factor, beta_fast, beta_slow, orig):
    """YaRN-interpolated frequencies, exactly the reference formula."""
    base = 1.0 / (theta ** (np.arange(half, dtype=np.float64) * 2.0 / dim))
    def corr(rot):
        return dim * np.log(orig / (rot * 2 * np.pi)) / (2 * np.log(theta))
    low, high = np.floor(corr(beta_fast)), np.ceil(corr(beta_slow))
    low, high = max(low, 0), min(high, dim - 1)
    span = max(high - low, 0.001)
    out = []
    for i, f in enumerate(base):
        extrapolate = 1.0 - np.clip((i - low) / span, 0.0, 1.0)
        out.append(f / factor * (1.0 - extrapolate) + f * extrapolate)
    return np.array(out)

def rope_interleaved(x, pos, theta, yarn=None):
    """GPT-J-style interleaved rope; x [T, heads, rd]."""
    half = x.shape[-1] // 2
    if yarn:
        freq = yarn_freqs(half, x.shape[-1], theta, *yarn)
    else:
        freq = 1.0 / (theta ** (np.arange(half, dtype=np.float64) * 2.0 / x.shape[-1]))
    ang = pos[:, None].astype(np.float64) * freq[None, :]       # [T, half]
    cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    out = x.copy()
    for i in range(half):
        a, b = x[..., 2 * i].copy(), x[..., 2 * i + 1].copy()
        out[..., 2 * i] = a * cos[:, None, i] - b * sin[:, None, i]
        out[..., 2 * i + 1] = b * cos[:, None, i] + a * sin[:, None, i]
    return out

W = {}
def rnd(shape, std=0.05):
    return (rng.standard_normal(shape) * std).astype(np.float32)

W["embed_tokens.weight"] = rnd((V, H))
W["lm_head.weight"] = rnd((V, H))
QK = NOPE + RD
for i in range(NLAYERS):
    p = f"layers.{i}."
    W[p + "input_layernorm.weight"] = 1.0 + rnd((H,), 0.1)
    W[p + "self_attn.q_a_proj.weight"] = rnd((QLORA, H))
    W[p + "self_attn.q_a_layernorm.weight"] = 1.0 + rnd((QLORA,), 0.1)
    W[p + "self_attn.q_b_proj.weight"] = rnd((NH * QK, QLORA))
    W[p + "self_attn.kv_a_proj_with_mqa.weight"] = rnd((KVLORA + RD, H))
    W[p + "self_attn.kv_a_layernorm.weight"] = 1.0 + rnd((KVLORA,), 0.1)
    W[p + "self_attn.kv_b_proj.weight"] = rnd((NH * (NOPE + VD), KVLORA))
    W[p + "self_attn.o_proj.weight"] = rnd((H, NH * VD))
    W[p + "post_attention_layernorm.weight"] = 1.0 + rnd((H,), 0.1)
    W[p + "mlp.gate_proj.weight"] = rnd((INTER, H))
    W[p + "mlp.up_proj.weight"] = rnd((INTER, H))
    W[p + "mlp.down_proj.weight"] = rnd((H, INTER))
W["norm.weight"] = 1.0 + rnd((H,), 0.1)
W = {k: v.astype(np.float32) for k, v in W.items()}

tokens = np.array([1, 5, 9, 2, 7, 3], dtype=np.int64)
T = len(tokens)
pos = np.arange(T)
x = W["embed_tokens.weight"][tokens][None, :, :].astype(np.float32)

def mla_attention(x, i, yarn=None, gain_sq=1.0):
    """Expanded reference form, exactly per HF modeling."""
    p = f"layers.{i}.self_attn."
    Tcur = x.shape[1]
    q_resid = rms_norm(x @ W[p + "q_a_proj.weight"].T, W[p + "q_a_layernorm.weight"])
    q = (q_resid @ W[p + "q_b_proj.weight"].T).reshape(1, Tcur, NH, QK)
    q_nope, q_rot = q[..., :NOPE], q[..., NOPE:]
    compressed = x @ W[p + "kv_a_proj_with_mqa.weight"].T          # [1,T,KVLORA+RD]
    kv_pass, k_rot = compressed[..., :KVLORA], compressed[..., KVLORA:]
    c_kv = rms_norm(kv_pass, W[p + "kv_a_layernorm.weight"])       # [1,T,KVLORA]
    k_rot = rope_interleaved(k_rot.reshape(Tcur, 1, RD), pos, THETA, yarn)         # [T,1,RD]
    q_rot = rope_interleaved(q_rot.reshape(Tcur, NH, RD), pos, THETA, yarn)
    # expand per head
    kvb = (c_kv @ W[p + "kv_b_proj.weight"].T).reshape(1, Tcur, NH, NOPE + VD)
    k_nope, v = kvb[..., :NOPE], kvb[..., NOPE:]
    # K = cat(k_nope, broadcast k_rot)  per head: [T,NH,QK]
    kb = np.concatenate([k_nope[0], np.broadcast_to(k_rot, (Tcur, NH, RD))], axis=-1)
    qb = np.concatenate([q_nope[0], q_rot], axis=-1)               # [T,NH,QK]
    scale = QK ** -0.5 * gain_sq
    out = np.zeros((Tcur, NH, VD), dtype=np.float32)
    qi = np.arange(Tcur)[:, None]; ki = np.arange(Tcur)[None, :]
    mask = ki <= qi
    for h in range(NH):
        scores = qb[:, h, :] @ kb[:, h, :].T * scale               # [T,T]
        scores = np.where(mask, scores, -np.inf)
        probs = np.exp(scores - scores.max(-1, keepdims=True))
        probs /= probs.sum(-1, keepdims=True)
        out[:, h, :] = probs @ v[0, :, h, :]
    return out.reshape(1, Tcur, NH * VD) @ W[p + "o_proj.weight"].T

def swiglu(h, gw, uw, dw):
    return (silu(h @ gw.T) * (h @ uw.T)) @ dw.T

# ── second fixture: same weights, DeepSeek-style YaRN rope scaling ─────────
YARN = (40.0, 32.0, 1.0, 256)   # factor, beta_fast, beta_slow, original positions
MSCALE = 0.1 * 0.707 * np.log(40.0) + 1.0
GAIN_SQ = float(MSCALE ** 2)

def forward_with(yarn=None, gain_sq=1.0):
    xx = W["embed_tokens.weight"][tokens][None, :, :].astype(np.float32)
    for i in range(NLAYERS):
        p = f"layers.{i}."
        xx = xx + mla_attention(rms_norm(xx, W[p + "input_layernorm.weight"]), i, yarn, gain_sq)
        h = rms_norm(xx, W[p + "post_attention_layernorm.weight"])
        xx = xx + swiglu(h, W[p + "mlp.gate_proj.weight"], W[p + "mlp.up_proj.weight"], W[p + "mlp.down_proj.weight"])
    xx = rms_norm(xx, W["norm.weight"])
    return xx @ W["lm_head.weight"].T

logits = forward_with()
logits_yarn = forward_with(YARN, GAIN_SQ)


os.makedirs(out_dir, exist_ok=True)
config = {
    "architectures": ["Glm4MoeLiteForCausalLM"],
    "model_type": "glm4_moe_lite",
    "hidden_size": H, "intermediate_size": INTER, "num_hidden_layers": NLAYERS,
    "num_attention_heads": NH, "num_key_value_heads": NH,
    "vocab_size": V, "max_position_embeddings": 512,
    "rms_norm_eps": EPS, "rope_theta": THETA,
    "q_lora_rank": QLORA, "kv_lora_rank": KVLORA,
    "qk_nope_head_dim": NOPE, "qk_rope_head_dim": RD, "v_head_dim": VD,
    "tie_word_embeddings": False, "attention_bias": False,
}
json.dump(config, open(f"{out_dir}/config.json", "w"), indent=1)

header, offset, blob = {}, 0, b""
for name, arr in W.items():
    data = arr.astype(np.float32).tobytes()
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

yarn_dir = out_dir + "_yarn"
os.makedirs(yarn_dir, exist_ok=True)
config_yarn = dict(config)
config_yarn["rope_scaling"] = {
    "type": "yarn", "factor": 40.0, "beta_fast": 32.0, "beta_slow": 1.0,
    "mscale": 0.707, "mscale_all_dim": 0.707, "original_max_position_embeddings": 256,
}
json.dump(config_yarn, open(f"{yarn_dir}/config.json", "w"), indent=1)
import shutil
shutil.copy(f"{out_dir}/model.safetensors", f"{yarn_dir}/model.safetensors")
np.save(f"{yarn_dir}/ref_logits.npy", logits_yarn[0].astype(np.float32))
print("yarn fixture written:", yarn_dir, "| checksum", float(logits_yarn.sum()))

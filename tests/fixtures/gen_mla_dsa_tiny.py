#!/usr/bin/env python3
"""Tiny MLA + DSA indexer (GLM-5-style DeepSeek Sparse Attention) fixture.

The reference indexer/attention math below is written from the HF
`modeling_glm_moe_dsa.py` specification, independently of trit's Rust
implementation: per-query causal scoring with ReLU-clamped indexer dots,
weights_proj head combination, top-k selection, and attention restricted to
the selected positions with no further causal mask. The geometry is tiny and
`index_topk=3` with T=6, so the sparse path is genuinely exercised.

Usage: python3 tests/fixtures/gen_mla_dsa_tiny.py
"""
import json, os, struct, sys
import numpy as np

rng = np.random.default_rng(77)
out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "mla_dsa_tiny")

H, INTER, V = 64, 96, 80
NH = 4
QLORA, KVLORA, NOPE, RD, VD = 32, 24, 8, 8, 12
IH, ID, TOPK = 4, 16, 3          # indexer heads, indexer head width, selection budget
EPS = 1e-6
THETA = 1e6
NLAYERS = 2

def rms_norm(x, w, eps=EPS):
    return x * (1.0 / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps)) * w

def layer_norm(x, w, b, eps=1e-6):
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b

def silu(x):
    return x / (1.0 + np.exp(-x))

def rope_interleaved(x, pos, theta):
    """GPT-J-style interleaved rope; x [T, heads, rd]."""
    half = x.shape[-1] // 2
    freq = 1.0 / (theta ** (np.arange(half, dtype=np.float64) * 2.0 / x.shape[-1]))
    ang = pos[:, None].astype(np.float64) * freq[None, :]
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
    # indexer weights
    W[p + "self_attn.indexer.wq_b.weight"] = rnd((IH * ID, QLORA))
    W[p + "self_attn.indexer.wk.weight"] = rnd((ID, H))
    W[p + "self_attn.indexer.k_norm.weight"] = 1.0 + rnd((ID,), 0.1)
    W[p + "self_attn.indexer.k_norm.bias"] = rnd((ID,), 0.05)
    W[p + "self_attn.indexer.weights_proj.weight"] = rnd((IH, H), 0.2)
    W[p + "post_attention_layernorm.weight"] = 1.0 + rnd((H,), 0.1)
    W[p + "mlp.gate_proj.weight"] = rnd((INTER, H))
    W[p + "mlp.up_proj.weight"] = rnd((INTER, H))
    W[p + "mlp.down_proj.weight"] = rnd((H, INTER))
W["norm.weight"] = 1.0 + rnd((H,), 0.1)
# shared-indexer layers carry no indexer weights (GLM-5.2/5.3 checkpoint layout)
for name in ["wq_b.weight", "wk.weight", "k_norm.weight", "k_norm.bias", "weights_proj.weight"]:
    del W["layers.1.self_attn.indexer." + name]
W = {k: v.astype(np.float32) for k, v in W.items()}

tokens = np.array([1, 5, 9, 2, 7, 3], dtype=np.int64)
T = len(tokens)
pos = np.arange(T)

SHARED = [False, True]   # layer 1 reuses layer 0's selection (GLM-5.2 style)

def dsa_attention(x, i, shared_idx):
    """Expanded MLA + DSA reference, exactly per the HF spec."""
    p = f"layers.{i}.self_attn."
    Tcur = x.shape[1]
    q_resid = rms_norm(x @ W[p + "q_a_proj.weight"].T, W[p + "q_a_layernorm.weight"])
    q = (q_resid @ W[p + "q_b_proj.weight"].T).reshape(1, Tcur, NH, QK)
    q_nope, q_rot = q[..., :NOPE], q[..., NOPE:]
    compressed = x @ W[p + "kv_a_proj_with_mqa.weight"].T
    kv_pass, k_rot = compressed[..., :KVLORA], compressed[..., KVLORA:]
    c_kv = rms_norm(kv_pass, W[p + "kv_a_layernorm.weight"])
    k_rot = rope_interleaved(k_rot.reshape(Tcur, 1, RD), pos, THETA)
    q_rot = rope_interleaved(q_rot.reshape(Tcur, NH, RD), pos, THETA)

    # ── indexer: computed on full-indexer layers, reused on shared ─────
    if SHARED[i]:
        selected = shared_idx
    else:
        iq = (q_resid @ W[p + "indexer.wq_b.weight"].T).reshape(Tcur, IH, ID)  # [T,IH,ID]
        ik = layer_norm(x[0] @ W[p + "indexer.wk.weight"].T, W[p + "indexer.k_norm.weight"], W[p + "indexer.k_norm.bias"])  # [T,ID]
        # rope FIRST RD dims, interleaved
        iq_rot = rope_interleaved(iq[..., :RD].copy(), pos, THETA)
        ik_rot = rope_interleaved(ik[:, None, :RD].copy(), pos, THETA)[:, 0, :]
        iq = np.concatenate([iq_rot, iq[..., RD:]], axis=-1)
        ik = np.concatenate([ik_rot, ik[:, RD:]], axis=-1)
        w = (x[0] @ W[p + "indexer.weights_proj.weight"].T) / np.sqrt(IH)      # [T,IH]
        # per-query causal top-k
        selected = []
        for s in range(Tcur):
            scores = np.zeros(s + 1, dtype=np.float32)
            for t in range(s + 1):
                acc = 0.0
                for h in range(IH):
                    raw = float(iq[s, h] @ ik[t]) / np.sqrt(ID)
                    acc += w[s, h] * max(raw, 0.0)
                scores[t] = acc
            k = min(TOPK, s + 1)
            # by descending score, ties ascending position; output ascending
            order = sorted(range(s + 1), key=lambda t: (-scores[t], t))[:k]
            selected.append(sorted(order))

    # ── expanded attention over the selected positions only ─────────────
    kvb = (c_kv @ W[p + "kv_b_proj.weight"].T).reshape(1, Tcur, NH, NOPE + VD)
    k_nope, v = kvb[..., :NOPE], kvb[..., NOPE:]
    kb = np.concatenate([k_nope[0], np.broadcast_to(k_rot, (Tcur, NH, RD))], axis=-1)
    qb = np.concatenate([q_nope[0], q_rot], axis=-1)
    scale = QK ** -0.5
    out = np.zeros((Tcur, NH, VD), dtype=np.float32)
    for h in range(NH):
        scores = qb[:, h, :] @ kb[:, h, :].T * scale
        for s in range(Tcur):
            mask = np.full(Tcur, -np.inf, dtype=np.float32)
            mask[selected[s]] = 0.0
            sc = scores[s] + mask
            probs = np.exp(sc - sc.max())
            probs /= probs.sum()
            out[s, h, :] = probs @ v[0, :, h, :]
    return out.reshape(1, Tcur, NH * VD) @ W[p + "o_proj.weight"].T, selected

def swiglu(h, gw, uw, dw):
    return (silu(h @ gw.T) * (h @ uw.T)) @ dw.T

xx = W["embed_tokens.weight"][tokens][None, :, :].astype(np.float32)
shared_idx = None
for i in range(NLAYERS):
    p = f"layers.{i}."
    attn_out, sel = dsa_attention(rms_norm(xx, W[p + "input_layernorm.weight"]), i, shared_idx)
    shared_idx = sel
    xx = xx + attn_out
    h = rms_norm(xx, W[p + "post_attention_layernorm.weight"])
    xx = xx + swiglu(h, W[p + "mlp.gate_proj.weight"], W[p + "mlp.up_proj.weight"], W[p + "mlp.down_proj.weight"])
xx = rms_norm(xx, W["norm.weight"])
logits = xx @ W["lm_head.weight"].T

os.makedirs(out_dir, exist_ok=True)
config = {
    "architectures": ["GlmMoeDsaForCausalLM"],
    "model_type": "glm_moe_dsa",
    "hidden_size": H, "intermediate_size": INTER, "num_hidden_layers": NLAYERS,
    "num_attention_heads": NH, "num_key_value_heads": NH,
    "vocab_size": V, "max_position_embeddings": 512,
    "rms_norm_eps": EPS, "rope_theta": THETA,
    "q_lora_rank": QLORA, "kv_lora_rank": KVLORA,
    "qk_nope_head_dim": NOPE, "qk_rope_head_dim": RD, "v_head_dim": VD,
    "index_n_heads": IH, "index_head_dim": ID, "index_topk": TOPK,
    "indexer_types": ["full", "shared"],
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
np.save(f"{out_dir}/tokens.npy", tokens)
print("dsa fixture written:", out_dir, "| checksum", float(logits.sum()))

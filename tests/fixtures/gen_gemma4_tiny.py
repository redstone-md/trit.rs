#!/usr/bin/env python3
"""Generates the tiny Gemma-4-shaped HF checkpoint fixtures and their NumPy
reference logits (see tests/gemma4_parity.rs). Requires only numpy.

  gemma4tiny          26B/31B-style: K=V global layers, alternating layer types
  gemma4tiny_kvshare  E2B/E4B-style: KV sharing (`num_kv_shared_layers`),
                      per-layer embeddings, double-wide MLPs on the KV-shared
                      layers, separate values on the global layers

Usage: python3 tests/fixtures/gen_gemma4_tiny.py [output root]
"""

import json, os, struct, sys
import numpy as np

EPS = 1e-6
SOFTCAP = 30.0
THETA_S, THETA_G, FRAC = 1e4, 1e6, 0.25

# Tiny but shape-heterogeneous: sliding layers rotate their whole head with
# theta 1e4, global layers have a wider head with proportional rope (theta
# 1e6, factor 0.25).
VARIANTS = {
    "gemma4tiny": dict(
        H=64, INTER=128, V=96, NH=4, HD_S=16, HD_G=32, KV_S=2, KV_G=1,
        types="sfsf",         # layers 1 and 3 are full_attention
        window=8,             # sliding window (HF semantics: self + W-1 back)
        k_eq_v=True, shared=0, ple=0, double_wide=False,
        tokens=[1, 5, 9, 2, 7, 3],
    ),
    # Layers 3-5 reuse the keys and values of the last earlier layer of their
    # type: 3 and 4 those of layer 1 (sliding; not the directly preceding
    # layer 2), 5 those of layer 2 (full). The window is shorter than the
    # sequence, so shared sliding layers really mask the producer's keys.
    "gemma4tiny_kvshare": dict(
        H=32, INTER=48, V=64, NH=4, HD_S=8, HD_G=16, KV_S=2, KV_G=None,
        types="ssfssf",
        window=4,
        k_eq_v=False, shared=3, ple=8, double_wide=True,
        tokens=[1, 5, 9, 2, 7, 3, 11, 4, 60, 8],
    ),
}

def rms_norm(x, w, eps=EPS):
    return x * (1.0 / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps)) * w

def rms_norm_unit(x, eps=EPS):
    return x * (1.0 / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps))

def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))

def rope(x, pos, theta, head_dim, factor=1.0):
    """rotate-half rope over the whole head; x [B, T, nh, hd]. Gemma 4 global
    layers ("proportional"): the leading int(factor*hd/2) slots rotate with
    the full-width spectrum, the rest pass through (zero frequency). factor
    1.0 is plain rope."""
    half = head_dim // 2
    rotated = int(factor * head_dim / 2)
    freq = np.zeros(half, dtype=np.float64)
    freq[:rotated] = 1.0 / (theta ** (np.arange(rotated, dtype=np.float64) * 2.0 / head_dim))
    ang = pos[:, None].astype(np.float64) * freq[None, :]      # [T, half]
    cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    x1, x2 = x[..., :half], x[..., half:2 * half]
    out = x.copy()
    out[..., :half] = x1 * cos[:, None, :] - x2 * sin[:, None, :]
    out[..., half:2 * half] = x2 * cos[:, None, :] + x1 * sin[:, None, :]
    return out

def generate(name, s, out_dir):
    rng = np.random.default_rng(42)
    H, INTER, V, NH = s["H"], s["INTER"], s["V"], s["NH"]
    L, D = len(s["types"]), s["ple"]
    full = [t == "f" for t in s["types"]]
    kv_g = s["KV_G"] or s["KV_S"]     # no global override: the base KV heads
    geom = lambda i: (s["HD_G"], kv_g) if full[i] else (s["HD_S"], s["KV_S"])
    first_shared = L - s["shared"]
    # The last layer of each type before the shared ones stores its keys and
    # values; the shared layers of that type reuse them (kv_sharing_modes).
    store = {max(j for j in range(first_shared) if full[j] == f): f for f in set(full)}

    W = {}
    def rnd(shape, std=0.05):
        return (rng.standard_normal(shape) * std).astype(np.float32)
    def norm_w(n):
        return (1.0 + rnd((n,), 0.1)).astype(np.float32)

    W["embed_tokens.weight"] = rnd((V, H))
    for i in range(L):
        hd, kv = geom(i)
        inter = INTER * (2 if s["double_wide"] and i >= first_shared else 1)
        p = f"layers.{i}."
        W[p + "input_layernorm.weight"] = norm_w(H)
        W[p + "self_attn.q_proj.weight"] = rnd((NH * hd, H))
        # KV-shared layers still carry (unused) k/v weights, as the E2B checkpoint does.
        W[p + "self_attn.k_proj.weight"] = rnd((kv * hd, H))
        if not (full[i] and s["k_eq_v"]):
            W[p + "self_attn.v_proj.weight"] = rnd((kv * hd, H))
        W[p + "self_attn.o_proj.weight"] = rnd((H, NH * hd))
        W[p + "self_attn.q_norm.weight"] = norm_w(hd)
        W[p + "self_attn.k_norm.weight"] = norm_w(hd)
        W[p + "post_attention_layernorm.weight"] = norm_w(H)
        W[p + "pre_feedforward_layernorm.weight"] = norm_w(H)
        W[p + "post_feedforward_layernorm.weight"] = norm_w(H)
        W[p + "mlp.gate_proj.weight"] = rnd((inter, H))
        W[p + "mlp.up_proj.weight"] = rnd((inter, H))
        W[p + "mlp.down_proj.weight"] = rnd((H, inter))
        if D:
            W[p + "per_layer_input_gate.weight"] = rnd((D, H), 0.2)
            W[p + "per_layer_projection.weight"] = rnd((H, D), 0.2)
            W[p + "post_per_layer_input_norm.weight"] = norm_w(H)
        # trained residual scalar — deliberately far from 1.0 (real range 0.02-0.9)
        W[p + "layer_scalar"] = np.array([0.35 + 0.2 * (i % 4)], dtype=np.float32)
    W["norm.weight"] = norm_w(H)
    if D:
        W["embed_tokens_per_layer.weight"] = rnd((V, L * D), 0.5)
        W["per_layer_model_projection.weight"] = rnd((L * D, H), 0.2)
        W["per_layer_projection_norm.weight"] = norm_w(D)

    # ---- reference forward (exactly modeling_gemma4.py) ----
    tokens = np.array(s["tokens"], dtype=np.int64)
    T = len(tokens)
    pos = np.arange(T)
    x = W["embed_tokens.weight"][tokens] * np.sqrt(H)     # scaled embedding
    x = x[None, :, :]                                     # [1, T, H]
    if D:
        # Per-layer inputs: token identity (scaled embedding of its own table)
        # plus a normalised projection of the main embedding, averaged.
        ident = (W["embed_tokens_per_layer.weight"][tokens] * np.sqrt(D)).reshape(1, T, L, D)
        proj = (x @ W["per_layer_model_projection.weight"].T) * H ** -0.5
        proj = rms_norm(proj.reshape(1, T, L, D), W["per_layer_projection_norm.weight"])
        per_layer = (proj + ident) * 2.0 ** -0.5

    shared_kv = {}
    def attention(x, i):
        hd, kv = geom(i)
        p = f"layers.{i}.self_attn."
        factor = FRAC if full[i] else 1.0
        theta = THETA_G if full[i] else THETA_S
        q = (x @ W[p + "q_proj.weight"].T).reshape(1, T, NH, hd)
        q = rope(rms_norm(q, W[p + "q_norm.weight"]), pos, theta, hd, factor)
        if i >= first_shared:
            k, v = shared_kv[full[i]]                    # reuse, no projections
        else:
            k = (x @ W[p + "k_proj.weight"].T).reshape(1, T, kv, hd)
            v = k.copy() if full[i] and s["k_eq_v"] else (x @ W[p + "v_proj.weight"].T).reshape(1, T, kv, hd)
            k = rope(rms_norm(k, W[p + "k_norm.weight"]), pos, theta, hd, factor)
            v = rms_norm_unit(v)                          # weightless v_norm, pre-cache
            if i in store:
                shared_kv[full[i]] = (k, v)
        rep = NH // k.shape[2]                            # GQA expand
        kh = np.repeat(k.transpose(0, 2, 1, 3), rep, axis=1)   # [1, NH, T, hd]
        vh = np.repeat(v.transpose(0, 2, 1, 3), rep, axis=1)
        qh = q.transpose(0, 2, 1, 3)
        scores = np.einsum("bhqd,bhkd->bhqk", qh, kh) * 1.0    # scaling = 1.0
        # mask: causal AND sliding (keys in (q-W, q]) on sliding layers
        qi = np.arange(T)[:, None]; ki = np.arange(T)[None, :]
        mask = ki <= qi
        if not full[i]:
            mask &= ki > qi - s["window"]
        scores = np.where(mask[None, None, :, :], scores, -np.inf)
        probs = np.exp(scores - scores.max(-1, keepdims=True))
        probs = probs / probs.sum(-1, keepdims=True)
        out = np.einsum("bhqk,bhkd->bhqd", probs, vh)
        out = out.transpose(0, 2, 1, 3).reshape(1, T, NH * hd)
        return out @ W[p + "o_proj.weight"].T

    for i in range(L):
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
        if D:
            g = gelu_tanh(x @ W[p + "per_layer_input_gate.weight"].T) * per_layer[:, :, i, :]
            h = rms_norm(g @ W[p + "per_layer_projection.weight"].T, W[p + "post_per_layer_input_norm.weight"])
            x = x + h
        x = x * W[p + "layer_scalar"]                     # whole stream scaled

    x = rms_norm(x, W["norm.weight"])
    logits = x @ W["embed_tokens.weight"].T               # tied embeddings
    logits = SOFTCAP * np.tanh(logits / SOFTCAP)          # final softcap

    # ---- write HF-layout checkpoint ----
    os.makedirs(out_dir, exist_ok=True)
    layer_types = ["full_attention" if f else "sliding_attention" for f in full]
    text = {
        "model_type": "gemma4_text",
        "hidden_size": H, "intermediate_size": INTER, "num_hidden_layers": L,
        "num_attention_heads": NH, "num_key_value_heads": s["KV_S"], "num_global_key_value_heads": s["KV_G"],
        "head_dim": s["HD_S"], "global_head_dim": s["HD_G"], "vocab_size": V,
        "max_position_embeddings": 512, "rms_norm_eps": EPS,
        "hidden_activation": "gelu_pytorch_tanh", "final_logit_softcapping": SOFTCAP,
        "attention_k_eq_v": s["k_eq_v"], "tie_word_embeddings": True,
        "attention_bias": False,
        "sliding_window": s["window"], "layer_types": layer_types,
        "rope_parameters": {
            "full_attention": {"partial_rotary_factor": FRAC, "rope_theta": THETA_G, "rope_type": "proportional"},
            "sliding_attention": {"rope_theta": THETA_S, "rope_type": "default"},
        },
        "hidden_size_per_layer_input": D,
    }
    if s["shared"] or D:
        text.update({"num_kv_shared_layers": s["shared"], "vocab_size_per_layer_input": V,
                     "use_double_wide_mlp": s["double_wide"]})
    config = {"architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4", "text_config": text}
    json.dump(config, open(f"{out_dir}/config.json", "w"), indent=1)

    # safetensors: 8-byte little-endian header len + JSON + raw f32 data
    header = {}
    offset = 0
    blob = b""
    for n, arr in W.items():
        data = arr.astype(np.float32).tobytes()
        header[f"model.language_model.{n}"] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [offset, offset + len(data)]}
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

root = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
for name, spec in VARIANTS.items():
    generate(name, spec, os.path.join(root, name))

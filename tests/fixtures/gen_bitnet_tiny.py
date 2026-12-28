#!/usr/bin/env python3
"""Generates tiny BitNet b1.58 checkpoints and NumPy reference logits.

Two models with the layout of `microsoft/bitnet-b1.58-2B-4T` (squared ReLU,
sub-norms before `o_proj` and `down_proj`) and of `1bitLLM/bitnet_b1_58-large`
(SiLU, the same norms under other names). Every projection quantises its
weights with one absmean scale and its inputs to int8 with one scale per token,
as `transformers`' `AutoBitLinear`.

`bitnet_tiny_packed` holds the first model as the published file does:
ternary codes of four rows per byte and a scale to multiply by.

Usage: python3 tests/fixtures/gen_bitnet_tiny.py
"""
import json, os, struct
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
H, INTER, V, NH, KV, LAYERS = 32, 48, 64, 4, 2, 2
HEAD = H // NH
EPS, THETA = 1e-5, 500000.0
TOKENS = np.array([1, 5, 9, 2, 7, 3, 60, 33])
PROJECTIONS = {
    "self_attn.q_proj": (H, H), "self_attn.k_proj": (KV * HEAD, H), "self_attn.v_proj": (KV * HEAD, H),
    "self_attn.o_proj": (H, H), "mlp.gate_proj": (INTER, H), "mlp.up_proj": (INTER, H), "mlp.down_proj": (H, INTER),
}


def rms_norm(x, w):
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + EPS) * w


def ternary(w):
    """Codes in {-1, 0, 1} and their scale (the mean magnitude)."""
    scale = np.maximum(np.abs(w).mean(), 1e-5)
    return np.clip(np.round(w / scale), -1, 1), scale


def bit_linear(x, w):
    s = 127 / np.maximum(np.abs(x).max(-1, keepdims=True), 1e-5)
    codes, scale = ternary(w)
    return (np.clip(np.round(x * s), -128, 127) / s) @ codes.T * scale


def rotate(x):
    """HuggingFace's rotary embedding of `x` [T, heads, HEAD]."""
    freq = 1.0 / THETA ** (np.arange(0, HEAD, 2) / HEAD)
    angle = np.arange(len(x))[:, None] * freq
    cos, sin = (np.concatenate([f(angle)] * 2, -1)[:, None] for f in (np.cos, np.sin))
    half = np.concatenate([-x[..., HEAD // 2:], x[..., :HEAD // 2]], -1)
    return x * cos + half * sin


def attention(x, p):
    t = len(x)
    q = rotate(bit_linear(x, p("self_attn.q_proj")).reshape(t, NH, HEAD))
    k = rotate(bit_linear(x, p("self_attn.k_proj")).reshape(t, KV, HEAD)).repeat(NH // KV, 1)
    v = bit_linear(x, p("self_attn.v_proj")).reshape(t, KV, HEAD).repeat(NH // KV, 1)
    scores = np.einsum("ihd,jhd->hij", q, k) / np.sqrt(HEAD)
    scores = np.where(np.tril(np.ones((t, t), bool)), scores, -np.inf)
    weights = np.exp(scores - scores.max(-1, keepdims=True))
    weights /= weights.sum(-1, keepdims=True)
    merged = np.einsum("hij,jhd->ihd", weights, v).reshape(t, H)
    return bit_linear(rms_norm(merged, p("self_attn.attn_sub_norm")), p("self_attn.o_proj"))


def mlp(x, p, act):
    hidden = act(bit_linear(x, p("mlp.gate_proj"))) * bit_linear(x, p("mlp.up_proj"))
    return bit_linear(rms_norm(hidden, p("mlp.ffn_sub_norm")), p("mlp.down_proj"))


def forward(w, act):
    x = w["embed_tokens.weight"][TOKENS]
    for i in range(LAYERS):
        p = lambda name: w[f"layers.{i}.{name}.weight"]
        x = x + attention(rms_norm(x, p("input_layernorm")), p)
        x = x + mlp(rms_norm(x, p("post_attention_layernorm")), p, act)
    return rms_norm(x, w["norm.weight"]) @ w["embed_tokens.weight"].T


def weights(rng):
    norm = lambda size: 1 + 0.3 * rng.standard_normal(size)
    w = {"embed_tokens.weight": rng.standard_normal((V, H)) * 0.5, "norm.weight": norm(H)}
    for i in range(LAYERS):
        for name, shape in PROJECTIONS.items():
            w[f"layers.{i}.{name}.weight"] = rng.standard_normal(shape) * 0.3
        for name, size in [("input_layernorm", H), ("post_attention_layernorm", H), ("self_attn.attn_sub_norm", H),
                           ("mlp.ffn_sub_norm", INTER)]:
            w[f"layers.{i}.{name}.weight"] = norm(size)
    # The checkpoint's precision is that of the reference.
    return {k: v.astype(np.float32).astype(np.float64) for k, v in w.items()}


def save(path, tensors):
    header, blob = {}, b""
    for name, a in tensors.items():
        data = a.tobytes()
        dtype = {"uint8": "U8", "float32": "F32"}[a.dtype.name]
        header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [len(blob), len(blob) + len(data)]}
        blob += data
    text = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text + blob)


def pack(codes):
    """Rows `r`, `r + rows/4`, ... of `codes + 1` in the bits 0-1, 2-3, ... of byte row `r`."""
    parts = np.split((codes + 1).astype(np.uint8), 4)
    return sum(part << (2 * i) for i, part in enumerate(parts)).astype(np.uint8)


def packed_tensors(w):
    out = {}
    for name, a in w.items():
        if name.removesuffix(".weight").split(".", 2)[-1] in PROJECTIONS:
            codes, scale = ternary(a)
            out[f"model.{name}"] = pack(codes)
            out[f"model.{name}_scale"] = np.array([scale], np.float32)
        else:
            out[f"model.{name}"] = a.astype(np.float32)
    return out


def write(name, tensors, config, logits=None):
    directory = os.path.join(HERE, name)
    os.makedirs(directory, exist_ok=True)
    config = {
        "hidden_size": H, "intermediate_size": INTER, "num_hidden_layers": LAYERS, "num_attention_heads": NH,
        "num_key_value_heads": KV, "vocab_size": V, "max_position_embeddings": 128, "rms_norm_eps": EPS,
        "rope_theta": THETA, "tie_word_embeddings": True, **config,
    }
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(config, f, indent=1)
    save(os.path.join(directory, "model.safetensors"), tensors)
    if logits is not None:
        np.save(os.path.join(directory, "ref_logits.npy"), logits.astype(np.float32))


def float_tensors(w, rename=lambda n: n):
    return {f"model.{rename(k)}": a.astype(np.float32) for k, a in w.items()}


def bitnet(mode):
    quant = {"quant_method": "bitnet", "linear_class": "autobitlinear", "quantization_mode": mode}
    return {"architectures": ["BitNetForCausalLM"], "model_type": "bitnet", "hidden_act": "relu2", "quantization_config": quant}


w = weights(np.random.default_rng(158))
write("bitnet_tiny", float_tensors(w), bitnet("online"), forward(w, lambda x: np.maximum(x, 0) ** 2))
write("bitnet_tiny_packed", packed_tensors(w), bitnet("offline"))
w = weights(np.random.default_rng(700))
write("bitnet_tiny_silu",
      float_tensors(w, lambda n: n.replace("attn_sub_norm", "inner_attn_ln").replace("ffn_sub_norm", "ffn_layernorm")),
      {"architectures": ["BitnetForCausalLM"], "model_type": "llama", "hidden_act": "silu", "input_bits": 8, "weight_bits": 1},
      forward(w, lambda x: x / (1 + np.exp(-x))))

#!/usr/bin/env python3
"""Generates a tiny GLM-5.3-Flash-shaped checkpoint fixture and its reference
logits (see tests/glm5_next_parity.rs). The logits come from the published
model code itself, `transformers.models.glm5_next` (5.27):

* four hyper-connected residual streams around every attention and MLP,
* KDA layers whose log-decay is bounded below (`gate_lower_bound`),
* NoPE MLA layers with a DSA indexer that scores groups of `index_kpool`
  tokens and always keeps the unfinished group,
* a clamped SwiGLU, dense in the first layer, then sigmoid-routed experts.

`model.safetensors` and `config.json` use the names of zai-org/GLM-5.3-Flash.
The same weights are also written as a split GGUF in the layout of llama.cpp's
`glm5-next` conversion (`conversion/glm.py`), whose first file holds the
metadata only, as those published by Unsloth.

Usage (needs torch, transformers and numpy):
    python3 tests/fixtures/gen_glm5_next_tiny.py
"""
import functools, json, os, struct, sys
import numpy as np
import torch
from transformers.models.glm5_next import modeling_glm5_next as reference
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig

rng = np.random.default_rng(53)
out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "glm5_next_tiny")

H, INTER, V, NLAYERS = 32, 48, 64, 5
MLA_LAYERS = [2, 4]
HEADS, KD, CONV, BOUND = 2, 16, 4, -5.0           # KDA geometry
QLORA, KVLORA, NOPE, VD = 24, 16, 8, 12           # MLA geometry
IH, ID, ITOPK, KPOOL = 2, 8, 8, 4                 # indexer: 2 groups of 4 tokens
NEXP, TOPK, EINTER = 4, 2, 16
SCALE, EPS, LIMIT = 2.5, 1e-5, 0.4                # a limit low enough to clamp
HC, HC_EPS, HC_ITERS = 4, 1e-6, 20

text = {
    "model_type": "glm5_next_text",
    "hidden_size": H, "intermediate_size": INTER, "num_hidden_layers": NLAYERS,
    "num_attention_heads": HEADS, "num_key_value_heads": HEADS, "head_dim": 0,
    "vocab_size": V, "max_position_embeddings": 1048576, "hidden_act": "silu",
    "rms_norm_eps": EPS, "tie_word_embeddings": False, "attention_bias": False, "pad_token_id": None,
    "layer_types": ["deepseek_sparse_attention" if i in MLA_LAYERS else "linear_attention" for i in range(NLAYERS)],
    "q_lora_rank": QLORA, "kv_lora_rank": KVLORA, "qk_nope_head_dim": NOPE, "qk_rope_head_dim": 0,
    "qk_head_dim": NOPE, "v_head_dim": VD, "mla_use_nope": True,
    "index_n_heads": IH, "index_head_dim": ID, "index_topk": ITOPK, "index_kpool": KPOOL,
    "index_kpool_always_select_tail": True, "index_kpool_compress": True, "indexer_types": ["full"] * NLAYERS,
    "linear_attn_config": {
        "num_heads": HEADS, "gate_lower_bound": BOUND, "head_dim": KD, "short_conv_kernel_size": CONV,
        "kda_layers": [i for i in range(NLAYERS) if i not in MLA_LAYERS], "full_attn_layers": MLA_LAYERS,
    },
    "first_k_dense_replace": 1, "mlp_layer_types": ["dense"] + ["sparse"] * (NLAYERS - 1),
    "n_routed_experts": NEXP, "num_experts_per_tok": TOPK, "moe_intermediate_size": EINTER, "n_shared_experts": 1,
    "n_group": 1, "topk_group": 1, "norm_topk_prob": True, "routed_scaling_factor": SCALE,
    "scoring_func": "sigmoid", "topk_method": "noaux_tc",
    "swiglu_limit": LIMIT, "mhc": True, "hc_mult": HC, "hc_eps": HC_EPS, "hc_sinkhorn_iters": HC_ITERS,
    "num_nextn_predict_layers": 0,
}

W = {}
def w(name, *shape, std=0.3, mean=0.0):
    # 16-bit values, so that the GGUF copy holds the same ones.
    W[name] = (rng.standard_normal(shape) * std + mean).astype(np.float16).astype(np.float32)

def mlp(p, width):
    w(p + "gate_proj.weight", width, H); w(p + "up_proj.weight", width, H); w(p + "down_proj.weight", H, width)

w("embed_tokens.weight", V, H, std=1.0)
w("norm.weight", H, std=0.1, mean=1.0)
w("lm_head.weight", V, H)
for i in range(NLAYERS):
    p = f"layers.{i}."
    a = p + "self_attn."
    for norm in ("input_layernorm", "post_attention_layernorm"):
        w(p + norm + ".weight", H, std=0.1, mean=1.0)
    for part in ("attn", "ffn"):
        w(p + f"hc_{part}_fn", (2 + HC) * HC, HC * H, std=0.1)
        w(p + f"hc_{part}_base", (2 + HC) * HC, std=0.7)
        w(p + f"hc_{part}_scale", 3, std=0.2, mean=0.8)
    if i in MLA_LAYERS:
        w(a + "q_a_proj.weight", QLORA, H); w(a + "q_a_layernorm.weight", QLORA, std=0.1, mean=1.0)
        w(a + "q_b_proj.weight", HEADS * NOPE, QLORA)
        w(a + "kv_a_proj_with_mqa.weight", KVLORA, H); w(a + "kv_a_layernorm.weight", KVLORA, std=0.1, mean=1.0)
        w(a + "kv_b_proj.weight", HEADS * (NOPE + VD), KVLORA)
        w(a + "o_proj.weight", H, HEADS * VD)
        x = a + "indexer."
        w(x + "wq_b.weight", IH * ID, QLORA); w(x + "wk.weight", ID, H); w(x + "weights_proj.weight", IH, H)
        w(x + "k_norm.weight", ID, std=0.1, mean=1.0); w(x + "k_norm.bias", ID, std=0.1)
        w(x + "index_kpool_compress_gate", ID, H); w(x + "index_kpool_compress_ape", KPOOL, ID)
    else:
        for c in ("q", "k", "v"):
            w(a + f"{c}_proj.weight", HEADS * KD, H); w(a + f"{c}_conv1d.weight", HEADS * KD, 1, CONV)
        w(a + "f_a_proj.weight", KD, H); w(a + "f_b_proj.weight", HEADS * KD, KD)
        w(a + "g_a_proj.weight", KD, H); w(a + "g_b_proj.weight", HEADS * KD, KD)
        w(a + "b_proj.weight", HEADS, H); w(a + "o_proj.weight", H, HEADS * KD)
        w(a + "o_norm.weight", KD, std=0.1, mean=1.0)
        w(a + "A_log", HEADS); w(a + "dt_bias", HEADS * KD, mean=-2.0)
    if i == 0:
        mlp(p + "mlp.", INTER)
    else:
        w(p + "mlp.gate.weight", NEXP, H); w(p + "mlp.gate.e_score_correction_bias", NEXP, std=0.1)
        for e in range(NEXP):
            mlp(p + f"mlp.experts.{e}.", EINTER)
        mlp(p + "mlp.shared_experts.", EINTER)

def module_state():
    """The weights under the module names of the transformers model."""
    state = {}
    for name, x in W.items():
        name = name.replace(".hc_attn_", ".attn_hc.").replace(".hc_ffn_", ".ffn_hc.")
        for part in ("f_a_proj.weight", "f_b_proj.weight", "dt_bias", "A_log"):
            name = name.replace(f"self_attn.{part}", f"self_attn.forget_gate.{part}")
        if ".mlp.experts." not in name and "_conv1d." not in name and name != "lm_head.weight":
            state[name] = x
    for i in range(NLAYERS):
        a, m = f"layers.{i}.self_attn.", f"layers.{i}.mlp.experts."
        if i not in MLA_LAYERS:
            state[a + "conv1d.weight"] = np.concatenate([W[a + f"{c}_conv1d.weight"] for c in "qkv"])
        if i > 0:
            pair = lambda e: np.concatenate([W[m + f"{e}.gate_proj.weight"], W[m + f"{e}.up_proj.weight"]])
            state[m + "gate_up_proj"] = np.stack([pair(e) for e in range(NEXP)])
            state[m + "down_proj"] = np.stack([W[m + f"{e}.down_proj.weight"] for e in range(NEXP)])
    return {name: torch.from_numpy(x) for name, x in state.items()}

# Kept in sync with TOKENS in tests/glm5_next_parity.rs: 30 tokens leave a tail of two.
tokens = [1, 5, 9, 2, 7, 3, 60, 11, 42, 8, 33, 19, 4, 27, 50, 6, 13, 38, 21, 0, 63, 17, 29, 44, 12, 55, 31, 24, 48, 10]
config = Glm5NextTextConfig(**text)
config._attn_implementation = "eager"
# So few heads often score several groups exactly zero. Of equals the reference
# then takes any, unless told to take the first, as trit does.
reference.select_topk_indices = functools.partial(reference.select_topk_indices, deterministic=True)
model = reference.Glm5NextTextModel(config).eval()
model.load_state_dict(module_state(), strict=True)
with torch.no_grad():
    run = lambda **kw: model(input_ids=torch.tensor([tokens]), **kw).last_hidden_state[0].numpy()
    hidden, cached = run(use_cache=False), run(use_cache=True)
assert np.abs(hidden - cached).max() < 1e-4, "the reference disagrees with itself"
logits = hidden @ W["lm_head.weight"].T

os.makedirs(out_dir, exist_ok=True)
top = {"architectures": ["Glm5NextForConditionalGeneration"], "model_type": "glm5_next", "text_config": text, "tie_word_embeddings": False}
json.dump(top, open(f"{out_dir}/config.json", "w"), indent=1)
header, offset, blob = {}, 0, b""
for name, x in W.items():
    hf_name = name if name.startswith("lm_head") else f"model.language_model.{name}"
    header[hf_name] = {"dtype": "F32", "shape": list(x.shape), "data_offsets": [offset, offset + x.nbytes]}
    offset += x.nbytes
    blob += x.tobytes()
head = json.dumps(header).encode()
with open(f"{out_dir}/model.safetensors", "wb") as f:
    f.write(struct.pack("<Q", len(head)) + head + blob)

LEAVES = {
    "input_layernorm.weight": "attn_norm.weight", "post_attention_layernorm.weight": "ffn_norm.weight",
    "q_proj.weight": "attn_q.weight", "k_proj.weight": "attn_k.weight", "v_proj.weight": "attn_v.weight",
    "o_proj.weight": "attn_output.weight", "f_a_proj.weight": "ssm_f_a.weight", "f_b_proj.weight": "ssm_f_b.weight",
    "g_a_proj.weight": "ssm_g_a.weight", "g_b_proj.weight": "ssm_g_b.weight", "b_proj.weight": "ssm_beta.weight",
    "o_norm.weight": "ssm_norm.weight", "dt_bias": "ssm_dt.bias", "q_a_proj.weight": "attn_q_a.weight",
    "q_a_layernorm.weight": "attn_q_a_norm.weight", "q_b_proj.weight": "attn_q_b.weight",
    "kv_a_proj_with_mqa.weight": "attn_kv_a_mqa.weight", "kv_a_layernorm.weight": "attn_kv_a_norm.weight",
    "indexer.wq_b.weight": "indexer.attn_q_b.weight", "indexer.wk.weight": "indexer.attn_k.weight",
    "indexer.weights_proj.weight": "indexer.proj.weight", "indexer.k_norm.weight": "indexer.k_norm.weight",
    "indexer.k_norm.bias": "indexer.k_norm.bias", "indexer.index_kpool_compress_ape": "indexer_compressor_ape.weight",
    "indexer.index_kpool_compress_gate": "indexer_compressor_gate.weight",
    "gate_proj.weight": "ffn_gate.weight", "up_proj.weight": "ffn_up.weight", "down_proj.weight": "ffn_down.weight",
    "gate.weight": "ffn_gate_inp.weight", "gate.e_score_correction_bias": "exp_probs_b.bias",
    "shared_experts.gate_proj.weight": "ffn_gate_shexp.weight", "shared_experts.up_proj.weight": "ffn_up_shexp.weight",
    "shared_experts.down_proj.weight": "ffn_down_shexp.weight",
}

def gguf_tensors():
    """(name, array) pairs as llama.cpp's glm5-next conversion writes them."""
    top_level = {"embed_tokens.weight": "token_embd.weight", "norm.weight": "output_norm.weight", "lm_head.weight": "output.weight"}
    for name, x in W.items():
        if name in top_level:
            yield top_level[name], x
            continue
        _, i, leaf = name.split(".", 2)
        b, leaf = f"blk.{i}.", leaf.removeprefix("self_attn.").removeprefix("mlp.")
        if leaf.startswith("hc_"):
            yield b + leaf + ".weight", x
        elif "_conv1d." in leaf:
            yield b + f"ssm_conv1d_{leaf[0]}.weight", x
        elif leaf == "A_log":
            yield b + "ssm_a", -np.exp(x)
        elif leaf == "kv_b_proj.weight":
            kv_b = x.reshape(HEADS, NOPE + VD, KVLORA)
            yield b + "attn_k_b.weight", kv_b[:, :NOPE].transpose(0, 2, 1)
            yield b + "attn_v_b.weight", kv_b[:, NOPE:]
        elif leaf.startswith("experts."):
            _, e, part, _ = leaf.split(".")
            if e == "0":
                stack = np.stack([W[f"layers.{i}.mlp.experts.{e}.{part}.weight"] for e in range(NEXP)])
                yield b + f"ffn_{part.removesuffix('_proj')}_exps.weight", stack
        else:
            yield b + LEAVES[leaf], x

def write_gguf(path, kv, tensors):
    """GGUF v3: metadata, tensor infos (dims reversed), 32-byte aligned data."""
    raw = lambda s: struct.pack("<Q", len(s)) + s.encode()
    formats = {"u32": (4, "<I"), "f32": (6, "<f"), "bool": (7, "<?"), "u16": (2, "<H")}
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for key, ty, val in kv:
        if ty == "str":
            out += raw(key) + struct.pack("<I", 8) + raw(val)
        elif isinstance(val, list):
            code, fmt = formats[ty]
            out += raw(key) + struct.pack("<IIQ", 9, code, len(val)) + b"".join(struct.pack(fmt, x) for x in val)
        else:
            code, fmt = formats[ty]
            out += raw(key) + struct.pack("<I", code) + struct.pack(fmt, val)
    offset, data = 0, b""
    for name, x in tensors:
        exact = x.ndim == 1 or "norm" in name or "ssm_conv1d" in name or "ffn_gate_inp" in name or "hc_" in name or "compressor" in name
        x = np.ascontiguousarray(x, np.float32 if exact else np.float16)
        out += raw(name) + struct.pack("<I", x.ndim) + struct.pack(f"<{x.ndim}Q", *reversed(x.shape))
        out += struct.pack("<IQ", 0 if exact else 1, offset)
        data += x.tobytes() + b"\0" * (-x.nbytes % 32)
        offset = len(data)
    out += b"\0" * (-len(out) % 32)
    with open(path, "wb") as f:
        f.write(out + data)

arch = "glm5-next"
metadata = [("general.architecture", "str", arch)] + [(f"{arch}.{k}", t, v) for k, t, v in [
    ("block_count", "u32", NLAYERS), ("context_length", "u32", 1048576), ("embedding_length", "u32", H),
    ("feed_forward_length", "u32", INTER), ("attention.head_count", "u32", HEADS),
    ("attention.layer_norm_rms_epsilon", "f32", EPS), ("expert_count", "u32", NEXP), ("expert_used_count", "u32", TOPK),
    ("expert_group_count", "u32", 1), ("expert_group_used_count", "u32", 1), ("expert_gating_func", "u32", 2),
    ("attention.head_count_kv", "u32", [int(i in MLA_LAYERS) for i in range(NLAYERS)]), ("vocab_size", "u32", V),
    ("ssm.conv_kernel", "u32", CONV), ("kda.head_dim", "u32", KD), ("kda.gate_lower_bound", "f32", BOUND),
    ("attention.q_lora_rank", "u32", QLORA), ("attention.kv_lora_rank", "u32", KVLORA), ("rope.dimension_count", "u32", 0),
    ("attention.key_length", "u32", KVLORA), ("attention.value_length", "u32", KVLORA),
    ("attention.key_length_mla", "u32", NOPE), ("attention.value_length_mla", "u32", VD),
    ("attention.indexer.head_count", "u32", IH), ("attention.indexer.key_length", "u32", ID),
    ("attention.indexer.top_k", "u32", ITOPK), ("attention.indexer.kpool", "u32", KPOOL),
    ("hyper_connection.count", "u32", HC), ("hyper_connection.sinkhorn_iterations", "u32", HC_ITERS),
    ("hyper_connection.epsilon", "f32", HC_EPS), ("leading_dense_block_count", "u32", 1),
    ("expert_feed_forward_length", "u32", EINTER), ("expert_shared_count", "u32", 1),
    ("expert_weights_scale", "f32", SCALE), ("expert_weights_norm", "bool", True),
    ("swiglu_clamp_exp", "f32", [LIMIT] * NLAYERS), ("swiglu_clamp_shexp", "f32", [LIMIT] * NLAYERS),
]]
tensors = list(gguf_tensors())
half = len(tensors) // 2
for no, part in enumerate([[], tensors[:half], tensors[half:]]):
    split = [("split.no", "u16", no), ("split.tensors.count", "u32", len(tensors)), ("split.count", "u16", 3)]
    write_gguf(f"{out_dir}/model-{no + 1:05}-of-00003.gguf", (metadata if no == 0 else []) + split, part)

np.save(f"{out_dir}/ref_logits.npy", logits.astype(np.float32))
print("fixture written:", out_dir, "| checksum", float(logits.sum()))

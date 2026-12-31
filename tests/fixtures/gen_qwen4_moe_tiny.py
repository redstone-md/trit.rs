#!/usr/bin/env python3
"""Generates a tiny Qwen4-MoE-shaped GGUF fixture and its reference logits (see
tests/qwen4_moe_parity.rs). The logits come from the published model code
itself, `transformers.models.qwen4_moe` (5.27):

* four residual streams, read through a low-rank gate per channel around every
  attention and MLP and before the output head, without any other layer norms,
* hashed bigram and trigram embeddings added in the second layer,
* Gated DeltaNet layers with a sigmoid output gate,
* attention over the best of the groups of four tokens that an indexer scores,
* softmax-routed experts and a gated shared one,
* a multi-token prediction head: transformers leaves it out, so its reference
  is the published decoder layer between the projections that llama.cpp's
  `qwen4exp` graph has around it.

The weights are written in the layout of llama.cpp's `qwen4exp` conversion
(`conversion/qwen4exp.py`): merged input projections, reordered value heads.

Usage (needs torch, transformers and numpy):
    python3 tests/fixtures/gen_qwen4_moe_tiny.py
"""
import functools, os, sys
import numpy as np
import torch
from gguf_file import write_gguf
from transformers.models.qwen4_moe import modeling_qwen4_moe as reference
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

rng = np.random.default_rng(44)
out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "qwen4_moe_tiny")

V, H, EPS, THETA, EOS = 64, 32, 1e-5, 10000.0, 2
FULL = [False, False, True, False, True]
HEADS, KV, HD, ROTARY = 4, 2, 16, 4               # attention
KD, KH, VH, CONV = 8, 2, 4, 4                     # Gated DeltaNet: 2 value heads per key head
IH, ID, BUDGET, POOL = 2, 8, 8, 4                 # indexer: 2 groups of 4 tokens
NEXP, TOPK, EINTER = 4, 2, 16
HC, RANK = 4, 8
PLE_LAYER, NGRAM, PLE_HEADS, PLE_WIDTH, PLE_CONV = 1, 3, 2, 8, 4

config = Qwen4MoeTextConfig(
    vocab_size=V, hidden_size=H, num_hidden_layers=len(FULL), rms_norm_eps=EPS, eos_token_id=EOS,
    num_attention_heads=HEADS, num_key_value_heads=KV, head_dim=HD,
    rope_parameters={"rope_type": "default", "rope_theta": THETA, "partial_rotary_factor": ROTARY / HD, "mrope_section": [1, 1, 0]},
    layer_types=["indexed_attention" if full else "linear_attention" for full in FULL],
    linear_key_head_dim=KD, linear_value_head_dim=KD, linear_num_key_heads=KH, linear_num_value_heads=VH,
    linear_conv_kernel_dim=CONV, output_gate_type="sigmoid",
    indexer_n_heads=IH, indexer_kv_heads=1, indexer_head_dim=ID, indexer_budget=BUDGET, indexer_compress_ratio=POOL,
    num_experts=NEXP, num_experts_per_tok=TOPK, moe_intermediate_size=EINTER, shared_expert_intermediate_size=EINTER,
    hc_count=HC, hc_lowrank=RANK, ple_layer_ids=[PLE_LAYER + 1], ple_embed_dim=(NGRAM - 1) * PLE_HEADS * PLE_WIDTH,
    ple_conv_kernel_size=PLE_CONV, ngram_size=NGRAM, heads_per_ngram=PLE_HEADS, ngram_vocab_size_base=40,
    make_ngram_vocab_size_divisible_by=16, split_ngram_parts=1,
)
config._attn_implementation = "eager"
# So few heads often score several groups exactly zero. Of equals the reference
# then takes any, unless told to take the first, as trit does.
reference.select_topk_indices = functools.partial(reference.select_topk_indices, deterministic=True)
model = reference.Qwen4MoeTextModel(config).eval()

def weight(name, shape):
    """Random values that 16 bits hold exactly, as the GGUF copy stores them."""
    std, mean = 0.3, 0.0
    if "norm" in name:
        # Stored by transformers as the difference from one, but for this one.
        std, mean = 0.1, float("linear_attn" in name)
    elif name.endswith("embed_tokens.weight") or "ngram_embedding" in name:
        std = 1.0
    elif name.endswith("dt_bias"):
        mean = -2.0
    return (rng.standard_normal(shape) * std + mean).astype(np.float16).astype(np.float32)

buffers = {name for name, _ in model.named_buffers()}
W = {name: weight(name, tuple(x.shape)) for name, x in model.state_dict().items() if name not in buffers}
model.load_state_dict({name: torch.from_numpy(x) for name, x in W.items()}, strict=False)
head = weight("lm_head.weight", (V, H))

# The prediction head: a layer like the third one, and what surrounds it.
mtp = torch.nn.ModuleDict({
    "layer": reference.Qwen4MoeTextDecoderLayer(config, FULL.index(True)),
    "mixer": reference.Qwen4MoeTextGatedResidual(config, use_combine=False),
    "enorm": reference.Qwen4MoeTextRMSNorm(H, eps=EPS),
    "hnorm": reference.Qwen4MoeTextRMSNorm(HC * H, eps=EPS),
    "fc": torch.nn.Linear(2 * H, H, bias=False),
}).eval()
M = {name: weight(name, tuple(x.shape)) for name, x in mtp.state_dict().items()}
mtp.load_state_dict({name: torch.from_numpy(x) for name, x in M.items()})
# Its block follows those of the model.
W.update({name.replace("layer.", f"layers.{len(FULL)}.", 1): x for name, x in M.items()})

# Kept in sync with TOKENS in tests/qwen4_moe_parity.rs: 30 tokens leave a tail
# of two, and token 2 ends the n-grams before it.
tokens = [1, 5, 9, 2, 7, 3, 60, 11, 42, 8, 33, 19, 4, 27, 50, 6, 13, 2, 21, 0, 63, 17, 29, 44, 12, 55, 31, 24, 48, 10]
with torch.no_grad():
    run = lambda **kw: model(input_ids=torch.tensor([tokens]), **kw).last_hidden_state[0].numpy()
    hidden, cached = run(use_cache=False), run(use_cache=True)
assert np.abs(hidden - cached).max() < 1e-4, "the reference disagrees with itself"
logits = hidden @ head.T

# Row p of the prediction head reads the streams after the last layer at p and
# token p + 1. Its layer takes the rotations and the mask that the model gives its own.
taken = {}
model.layers[FULL.index(True)].register_forward_pre_hook(lambda _, args, kw: taken.update(kw), with_kwargs=True)
model.hyper_connection_mixer.register_forward_pre_hook(lambda _, args: taken.update(streams=args[0]))
with torch.no_grad():
    model(input_ids=torch.tensor([tokens[:-1]]), use_cache=False)
    streams = mtp["hnorm"](taken.pop("streams")).unflatten(-1, (HC, H))
    embedded = mtp["enorm"](model.embed_tokens(torch.tensor([tokens[1:]])))
    pairs = torch.cat([embedded.unsqueeze(2).expand_as(streams), streams], -1)
    guessed = mtp["mixer"](mtp["layer"](mtp["fc"](pairs).flatten(-2), **taken))[0].numpy() @ head.T

def tiled(x, first=0, axis=0):
    """`x` with the value heads after the first `first` rows (or columns) repeated per key head."""
    x = np.moveaxis(x, axis, 0)
    heads = x[first:].reshape(KH, VH // KH, -1, *x.shape[1:])
    return np.moveaxis(np.concatenate([x[:first], heads.swapaxes(0, 1).reshape(x[first:].shape)]), 0, axis)

def gguf_tensors():
    """(name, array) pairs as llama.cpp's qwen4exp conversion writes them."""
    yield "token_embd.weight", W["embed_tokens.weight"]
    yield "output.weight", head
    head_block = f"blk.{len(FULL)}.nextn."
    yield head_block + "eh_proj.weight", W["fc.weight"]
    for norm in ("enorm", "hnorm"):
        yield f"{head_block}{norm}.weight", 1 + W[f"{norm}.weight"]
    streams = [("hyper_connection_mixer.", "output_hc_"), ("mixer.", head_block + "hc_head_")]
    for i, full in enumerate(FULL + [True]):
        p, b = f"layers.{i}.", f"blk.{i}."
        streams += [(p + "attn_hyper_connection.", b + "hc_attn_"), (p + "mlp_hyper_connection.", b + "hc_ffn_")]
        if full:
            a = p + "self_attn."
            for theirs, ours in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output")):
                yield f"{b}{ours}.weight", W[f"{a}{theirs}.weight"]
            for c in "qk":
                yield f"{b}attn_{c}_norm.weight", 1 + W[f"{a}{c}_norm.weight"]
                yield f"{b}indexer.{c}_norm.weight", 1 + W[f"{a}indexer.{c}_layernorm.weight"]
            q, k = np.split(W[a + "indexer.index_qk_proj.weight"], [IH * ID])
            yield b + "indexer.q_proj.weight", q
            yield b + "indexer.k_proj.weight", k
        else:
            a, keys = p + "linear_attn.", 2 * KH * KD
            yield b + "attn_qkv_gate.weight", np.concatenate([tiled(W[a + "in_proj_qkv.weight"], keys), tiled(W[a + "in_proj_z.weight"])])
            yield b + "ssm_beta_alpha.weight", np.concatenate([tiled(W[a + "in_proj_b.weight"]), tiled(W[a + "in_proj_a.weight"])])
            yield b + "ssm_conv1d.weight", tiled(W[a + "conv1d.weight"][:, 0], keys)
            yield b + "ssm_a", tiled(-np.exp(W[a + "A_log"]))
            yield b + "ssm_dt.bias", tiled(W[a + "dt_bias"])
            yield b + "ssm_norm.weight", W[a + "norm.weight"]
            yield b + "ssm_out.weight", tiled(W[a + "out_proj.weight"], axis=1)
        m = p + "mlp."
        yield b + "ffn_gate_inp.weight", W[m + "gate.weight"]
        yield b + "ffn_gate_inp_shexp.weight", W[m + "shared_expert_gate.weight"][0]
        gate, up = np.split(W[m + "experts.gate_up_proj"], 2, axis=1)
        for part, x in (("gate", gate), ("up", up), ("down", W[m + "experts.down_proj"])):
            yield f"{b}ffn_{part}_exps.weight", x
            yield f"{b}ffn_{part}_shexp.weight", W[f"{m}shared_expert.{part}_proj.weight"]
    for theirs, ours in streams:
        yield ours + "norm.weight", 1 + W[theirs + "hc_norm.weight"]
        yield ours + "up.weight", W[theirs + "input_mix_weight_up.weight"]
        down, inject = W[theirs + "input_mix_weight_down.weight"], W.get(theirs + "block_inject_weight.weight")
        yield (ours + "down.weight", down) if inject is None else (ours + "down_inject.weight", np.concatenate([down, inject]))
    p, b = f"layers.{PLE_LAYER}.ple.", f"blk.{PLE_LAYER}.ple_"
    yield "per_layer_token_embd.weight", W[p + "ple_embedding.ngram_embedding.weight"]
    yield b + "key.weight", W[p + "key_proj.weight"]
    yield b + "value.weight", W[p + "value_proj.weight"]
    yield b + "conv1d.weight", W[p + "conv1d.weight"][:, 0]
    for norm in ("key", "query", "conv"):
        yield f"{b}norm_{norm}.weight", 1 + W[f"{p}norm_{norm}.weight"]

def stored(name, x):
    """The values as the conversion stores them: in 16 bits unless small or sensitive."""
    exact = x.ndim == 1 or "ssm_conv1d" in name or "ffn_gate_inp" in name
    return name, x.astype(np.float32 if exact else np.float16)

ngrams = model.layers[PLE_LAYER].ple.ple_embedding
arch = "qwen4exp"
metadata = [("general.architecture", "str", arch)] + [(f"{arch}.{k}", t, v) for k, t, v in [
    ("block_count", "u32", len(FULL) + 1), ("nextn_predict_layers", "u32", 1), ("context_length", "u32", 1048576), ("embedding_length", "u32", H),
    ("attention.head_count", "u32", HEADS), ("attention.head_count_kv", "u32", KV),
    ("attention.key_length", "u32", HD), ("attention.value_length", "u32", HD),
    ("rope.dimension_count", "u32", ROTARY), ("rope.freq_base", "f32", THETA), ("rope.dimension_sections", "u32", [1, 1, 0, 0]),
    ("attention.layer_norm_rms_epsilon", "f32", EPS), ("expert_count", "u32", NEXP), ("expert_used_count", "u32", TOPK),
    ("expert_feed_forward_length", "u32", EINTER), ("expert_shared_feed_forward_length", "u32", EINTER),
    ("full_attention_interval", "u32", 4), ("attention.recurrent_layers", "bool", [not full for full in FULL + [True]]),
    ("ssm.conv_kernel", "u32", CONV), ("ssm.state_size", "u32", KD), ("ssm.group_count", "u32", KH),
    ("ssm.time_step_rank", "u32", VH), ("ssm.inner_size", "u32", VH * KD),
    ("hyper_connection.count", "u32", HC), ("hyper_connection.low_rank", "u32", RANK),
    ("attention.indexer.head_count", "u32", IH), ("attention.indexer.key_length", "u32", ID),
    ("attention.indexer.top_k", "u32", BUDGET), ("attention.compress_ratios", "u32", [POOL * full for full in FULL + [True]]),
    ("ple.layers", "u32", [PLE_LAYER]), ("ple.ngram_size", "u32", NGRAM), ("ple.heads_per_ngram", "u32", PLE_HEADS),
    ("ple.conv_kernel", "u32", PLE_CONV), ("ple.eos_token_id", "u32", EOS), ("embedding_length_per_layer_input", "u32", PLE_WIDTH),
    ("ple.layer_multipliers", "u64", ngrams.layer_multipliers.tolist()),
    ("ple.head_vocab_sizes", "u64", ngrams.head_vocab_sizes), ("ple.head_offsets", "u64", ngrams.head_offsets),
]]
os.makedirs(out_dir, exist_ok=True)
write_gguf(f"{out_dir}/model.gguf", metadata, [stored(name, x) for name, x in gguf_tensors()])
np.save(f"{out_dir}/ref_logits.npy", logits.astype(np.float32))
np.save(f"{out_dir}/ref_mtp_logits.npy", guessed.astype(np.float32))
print("fixture written:", out_dir, "| checksum", float(logits.sum()))

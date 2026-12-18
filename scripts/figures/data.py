"""Every number the README figures show, with where it comes from.

Change a measurement here and run `python3 scripts/figures/readme.py`: the
figures are drawn from these values only.
"""

MIB = 1024 * 1024

# --- Speed: trit vs llama.cpp --------------------------------------------------
# BENCHMARKS.md, "Results", Ternary-Bonsai-1.7B TQ2_0 GGUF loaded by both
# engines, tok/s: decode from the 10-run table of cb6ac3d
# (docs/bench/2026-12-18-quiet-r10), prefill from the 10-run table of d3f5a53
# ("Prefill after the thread-scaling work", docs/bench/2026-12-18-prefill-r10),
# whose changes left decode as it was. The figure shows 1 thread (the kernels
# alone) and 4 (every vCPU of the machine); the 2-thread rows lie between them
# and are in the note under it in both READMEs. Set PROVISIONAL for a run that
# is not to be quoted yet: it draws a warning badge.
SPEED_SOURCE = "BENCHMARKS.md"
PROVISIONAL = False
SPEED_RUNS = 10
SPEED_MACHINE = {"cpu": "Xeon", "ghz": 2.1, "vcpus": 4}
SPEED = [
    # (test, tokens, [(threads, (trit best, trit median), (llama.cpp best,
    # llama.cpp median), the ratio beyond the run's noise), ...]). Every pair of
    # runs favoured trit, decode and prefill alike (prefill pairs 1.09-1.38x on 4
    # threads). On 4 threads the fastest runs give only 1.09x: llama.cpp's
    # fastest prefill lay 15% above its median (spread 34%).
    ("decode", 128, [(1, (14.74, 13.76), (8.63, 8.01), True),
                     (4, (40.86, 38.77), (25.07, 23.69), True)]),
    ("prefill", 128, [(1, (50.96, 43.84), (31.87, 30.51), True),
                      (4, (141.90, 138.29), (130.50, 113.56), True)]),
]
# Perplexity on the first 20 windows of WikiText-2 `wiki.test.raw` (255 scored
# tokens each, 5100 in all), from the 5-run report of the same section
# (docs/bench/2026-12-18-quiet-r5).
PERPLEXITY = {"trit": 33.475, "llama.cpp": 33.4712, "tokens": 5100}

# --- Size on disk: Ternary-Bonsai-1.7B ---------------------------------------
# Parameters: `trit info` on the GGUF prints 1720.03 M; the exact count of the
# Qwen3-1.7B shape it reports (28 layers, hidden 2048, ffn 6144, 16/8 heads of
# 128, vocab 151669, tied embeddings) is 1 720 028 160. f16 is computed from
# it at 2 bytes per parameter. The other sizes are file sizes in bytes:
# the GGUF of BENCHMARKS.md (revision 666db98), the `.trit` written from it by
# `trit convert bonsai.gguf bonsai.trit` (default options, trit 43605be), and
# the adapter written by `trit finetune --targets all --rank 16 --adapter-out`
# on that `.trit` (17.43 M f16 values).
BONSAI_PARAMS = 1_720_028_160
SIZES = [
    # (form, bytes, trit's own format); the figure's words for each form are in charts.py
    ("f16", BONSAI_PARAMS * 2, False),
    ("gguf", 624_576_416, False),
    ("trit", 460_803_200, True),
    ("lora", 34_905_472, True),
]

# --- Ternary quantisation example -------------------------------------------
# Eight made-up 16-bit weights; the figure computes their absmean scale and
# ternary values exactly as src/quant does (RoundClip(w / mean|w|, -1, 1)).
WEIGHTS = [0.42, -0.07, -0.61, 0.03, 0.18, -0.35, 0.71, -0.02]

# --- Terminal: the quick start's first run ------------------------------------
# What `trit generate` printed, as it printed it: the prompt and the sampled
# continuation on stdout, the two timing lines on stderr. trit 43605be (release
# build), the bonsai.trit of the quick start, default sampling (temperature 0.8,
# random seed) and threads (4, one per vCPU) on a 4-vCPU Xeon VM at 2.3 GHz,
# shared with other jobs (load average 1.9). The third of three runs, whose
# decode speeds were 45.61, 44.45 and 44.85 tok/s.
DEMO_COMMAND = 'trit generate -m bonsai.trit -p "The capital of France is" -n 32'
DEMO_PROMPT = "The capital of France is"
DEMO_OUTPUT = ("The capital of France is Paris, which is known for its rich history and cultural significance. "
               "Paris has been a major city for centuries, and it is home to many famous landmarks, including")
DEMO_TIMINGS = [
    "prompt eval:     5 tokens in     67.0 ms (   74.64 tok/s)",
    "       eval:    32 tokens in    713.4 ms (   44.85 tok/s)",
]

## Environment

- date: 2026-12-18T12:23:19Z
- os: Linux 6.18.44-fc-v2836 x86_64 (Ubuntu 24.04.5 LTS)
- cpu: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 logical CPUs (4 cores x 1 threads, hypervisor KVM)
- isa flags: avx2 fma f16c avx_vnni avx512f avx512bw avx512vl avx512_vnni avx512_bf16 amx_int8
- frequency governor: n/a (no cpufreq: typical of VMs); no_turbo/boost: n/a
- memory: 15.7 GiB
- load average at start: 0.62 1.34 2.18
- trit: trit 0.3.0, source commit cb6ac3df2175, binary sha256 02d68b96998c06879ce676e1332db7442fc73664526d1fb12567a70c1ae5ac42
- llama.cpp: version: 1.1.1-dev (build 1, commit d264076) built with GNU 13.3.0 for Linux x86_64; checkout d2640767401f
- model (llama.cpp): bonsai-1.7b-tq2_0.gguf, 624576416 bytes, sha256 45c53aea7f5b5aec512e578c4b4fb784addd5c55fe55b7b284137ae764205bd9
- model (trit): bonsai-1.7b-tq2_0.gguf, 624576416 bytes (same file)
- settings: prefill 128 tokens, decode 128 tokens, 5 runs per engine, threads 1 2 4, llama.cpp decode depth 128 (as trit), pinning off
- load average at end: 3.35 2.56 2.27

## Speed (tok/s; ratio > 1: trit is faster)

| threads | test | trit best | trit median | llama.cpp best | llama.cpp median | trit/llama best | trit/llama median | spread trit / llama | runs |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | pp128 | 46.11 | 43.26 | 33.14 | 30.72 | **1.39×** | 1.41× | 20% / 10% | 5 / 5 |
| 1 | tg128 | 14.29 | 13.61 | 8.01 | 7.71 | **1.78×** | 1.77× | 12% / 11% | 5 / 5 |
| 2 | pp128 | 69.80 | 63.34 | 63.21 | 54.19 | **1.10×** | 1.17× | 26% / 36% | 5 / 5 |
| 2 | tg128 | 24.01 | 22.89 | 14.64 | 13.61 | **1.64×** | 1.68× | 15% / 15% | 5 / 5 |
| 4 | pp128 | 143.51 | 109.53 | 122.04 | 106.41 | **1.18×** | 1.03× | 36% / 45% | 5 / 5 |
| 4 | tg128 | 42.21 | 39.05 | 25.48 | 24.60 | **1.66×** | 1.59× | 20% / 21% | 5 / 5 |

## Perplexity

Text: wiki.test.raw (20 windows of 255 scored tokens, contexts 1..255, no BOS), 4 threads.

| engine | command | scored tokens | perplexity |
|---|---|---:|---:|
| trit | `perplexity --seq-len 255 --batch-size 1 --max-batches 20` | 5100 | 33.475 |
| llama.cpp | `llama-perplexity -c 129 -b 129 --ppl-stride 255 --chunks 20` (context 256) | 5100 | 33.4712 |

Relative difference (trit / llama.cpp - 1): +0.01%

## Environment

- date: 2026-12-18T12:35:40Z
- os: Linux 6.18.44-fc-v2836 x86_64 (Ubuntu 24.04.5 LTS)
- cpu: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 logical CPUs (4 cores x 1 threads, hypervisor KVM)
- isa flags: avx2 fma f16c avx_vnni avx512f avx512bw avx512vl avx512_vnni avx512_bf16 amx_int8
- frequency governor: n/a (no cpufreq: typical of VMs); no_turbo/boost: n/a
- memory: 15.7 GiB
- load average at start: 2.03 2.31 2.20
- trit: trit 0.3.0, source commit cb6ac3df2175, binary sha256 02d68b96998c06879ce676e1332db7442fc73664526d1fb12567a70c1ae5ac42
- llama.cpp: version: 1.1.1-dev (build 1, commit d264076) built with GNU 13.3.0 for Linux x86_64; checkout d2640767401f
- model (llama.cpp): bonsai-1.7b-tq2_0.gguf, 624576416 bytes, sha256 45c53aea7f5b5aec512e578c4b4fb784addd5c55fe55b7b284137ae764205bd9
- model (trit): bonsai-1.7b-tq2_0.gguf, 624576416 bytes (same file)
- settings: prefill 128 tokens, decode 128 tokens, 10 runs per engine, threads 1 2 4, llama.cpp decode depth 128 (as trit), pinning off
- load average at end: 2.46 1.93 1.95

## Speed (tok/s; ratio > 1: trit is faster)

| threads | test | trit best | trit median | llama.cpp best | llama.cpp median | trit/llama best | trit/llama median | spread trit / llama | runs |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | pp128 | 47.31 | 40.92 | 33.99 | 29.32 | **1.39×** | 1.40× | 35% / 23% | 10 / 10 |
| 1 | tg128 | 14.74 | 13.76 | 8.63 | 8.01 | **1.71×** | 1.72× | 14% / 13% | 10 / 10 |
| 2 | pp128 | 72.03 | 62.09 | 64.48 | 55.27 | **1.12×** | 1.12× | 36% / 56% | 10 / 10 |
| 2 | tg128 | 23.39 | 22.51 | 14.85 | 14.02 | **1.58×** | 1.61× | 11% / 13% | 10 / 10 |
| 4 | pp128 | 143.27 | 126.39 | 116.31 | 107.53 | **1.23×** | 1.18× | 41% / 26% | 10 / 10 |
| 4 | tg128 | 40.86 | 38.77 | 25.07 | 23.69 | **1.63×** | 1.64× | 19% / 11% | 10 / 10 |

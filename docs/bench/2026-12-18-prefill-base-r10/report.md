## Environment

- date: 2026-12-18T20:43:24Z
- os: Linux 6.18.44-fc-v2836 x86_64 (Ubuntu 24.04.5 LTS)
- cpu: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 logical CPUs (4 cores x 1 threads, hypervisor KVM)
- isa flags: avx2 fma f16c avx_vnni avx512f avx512bw avx512vl avx512_vnni avx512_bf16 amx_int8
- frequency governor: n/a (no cpufreq: typical of VMs); no_turbo/boost: n/a
- memory: 15.7 GiB
- load average at start: 2.31 1.95 1.72
- trit: trit 0.3.0, source commit unknown (binary outside a git checkout; pass --trit-src), binary sha256 02d68b96998c06879ce676e1332db7442fc73664526d1fb12567a70c1ae5ac42
- llama.cpp: version: 1.1.1-dev (build 1, commit d264076) built with GNU 13.3.0 for Linux x86_64; checkout d2640767401f
- model (llama.cpp): bonsai-1.7b-tq2_0.gguf, 624576416 bytes, sha256 45c53aea7f5b5aec512e578c4b4fb784addd5c55fe55b7b284137ae764205bd9
- model (trit): bonsai-1.7b-tq2_0.gguf, 624576416 bytes (same file)
- settings: prefill 128 tokens, decode 128 tokens, 10 runs per engine, threads 1 2 4, llama.cpp decode depth 128 (as trit), pinning off
- load average at end: 2.19 1.83 1.76

## Speed (tok/s; ratio > 1: trit is faster)

| threads | test | trit best | trit median | llama.cpp best | llama.cpp median | trit/llama best | trit/llama median | spread trit / llama | runs |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | pp128 | 46.91 | 41.61 | 35.48 | 32.24 | **1.32×** | 1.29× | 18% / 21% | 10 / 10 |
| 1 | tg128 | 16.45 | 15.55 | 8.51 | 8.18 | **1.93×** | 1.90× | 10% / 9% | 10 / 10 |
| 2 | pp128 | 70.67 | 68.25 | 65.29 | 61.84 | **1.08×** | 1.10× | 13% / 14% | 10 / 10 |
| 2 | tg128 | 24.99 | 23.45 | 15.09 | 14.38 | **1.66×** | 1.63× | 13% / 9% | 10 / 10 |
| 4 | pp128 | 144.80 | 138.24 | 135.42 | 118.04 | **1.07×** | 1.17× | 25% / 28% | 10 / 10 |
| 4 | tg128 | 43.20 | 39.77 | 27.14 | 25.48 | **1.59×** | 1.56× | 18% / 16% | 10 / 10 |

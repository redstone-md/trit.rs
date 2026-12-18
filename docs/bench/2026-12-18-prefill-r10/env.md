## Environment

- date: 2026-12-18T20:26:11Z
- os: Linux 6.18.44-fc-v2836 x86_64 (Ubuntu 24.04.5 LTS)
- cpu: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 logical CPUs (4 cores x 1 threads, hypervisor KVM)
- isa flags: avx2 fma f16c avx_vnni avx512f avx512bw avx512vl avx512_vnni avx512_bf16 amx_int8
- frequency governor: n/a (no cpufreq: typical of VMs); no_turbo/boost: n/a
- memory: 15.7 GiB
- load average at start: 0.33 0.97 1.31
- trit: trit 0.3.0, source commit unknown (binary outside a git checkout; pass --trit-src), binary sha256 ed18bf1175d32fcc743a7748d1aca83077a9319c11ed466d7f71aec959ff7b75
- llama.cpp: version: 1.1.1-dev (build 1, commit d264076) built with GNU 13.3.0 for Linux x86_64; checkout d2640767401f
- model (llama.cpp): bonsai-1.7b-tq2_0.gguf, 624576416 bytes, sha256 45c53aea7f5b5aec512e578c4b4fb784addd5c55fe55b7b284137ae764205bd9
- model (trit): bonsai-1.7b-tq2_0.gguf, 624576416 bytes (same file)
- settings: prefill 128 tokens, decode 128 tokens, 10 runs per engine, threads 1 2 4, llama.cpp decode depth 128 (as trit), pinning off
- load average at end: 2.31 1.95 1.72

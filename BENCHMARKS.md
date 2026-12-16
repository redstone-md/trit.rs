# Benchmarks: trit vs llama.cpp

This document explains how trit's speed is compared with llama.cpp, how to reproduce the
comparison, and what the current numbers are. The comparison is scripted
([`scripts/bench/compare.sh`](scripts/bench/compare.sh)) so that any claim in the
README or the changelog can be checked on any machine with three commands.

## Reproduce in three commands

```bash
scripts/bench/fetch.sh --wikitext --llama ../llama.cpp --build   # model, text, llama.cpp d264076
cargo build --release                                            # target/release/trit
scripts/bench/compare.sh --llama ../llama.cpp --model models/Ternary-Bonsai-1.7B-TQ2_0.gguf \
    --ppl models/wiki.test.raw --ppl-chunks 20
```

`fetch.sh` downloads the model and WikiText-2 into `models/` and checks their sha256;
`--llama DIR --build` clones llama.cpp at the pinned commit and builds `llama-bench`,
`llama-perplexity` and `llama-tokenize` (Release, `GGML_NATIVE=ON`). Leave out `--build`
(or `--llama`) to use a llama.cpp you already have: `compare.sh --llama` accepts a
checkout, a build directory or a `bin` directory.

`compare.sh` prints a Markdown report and keeps everything in
`bench-results/<UTC timestamp>/`: `report.md`, `env.md` (machine and versions),
`samples.csv` (every run, with the load average at the time), `summary.csv`, `ppl.md`
and the raw output of every process in `logs/`. `compare.sh --summarize DIR` re-prints
the table of an earlier run. Useful options (`--help` lists all):

| Option | Default | Meaning |
|---|---|---|
| `-t "1 2 4"` | powers of two up to `nproc`, and `nproc` | thread counts |
| `-p N`, `-n N` | 128, 128 | prefill and decode lengths |
| `-r R` | 5 | runs per engine and thread count |
| `--trit-model FILE` | the GGUF | e.g. a `.trit` converted from the same GGUF |
| `--pin` | off | run each process under `taskset -c 0-(T-1)` |
| `--no-depth` | off | let llama.cpp decode from an empty context (see below) |
| `--csv` | off | also print the summary as CSV |
| `--ppl FILE` | off | also compare perplexity on a text file |
| `--trit-args`, `--llama-args` | none | extra flags, e.g. `--llama-args "-fa off"` |

## What is measured

**Model.** [Ternary-Bonsai-1.7B in TQ2_0](https://huggingface.co/ewchampion/Ternary-Bonsai-1.7B-TQ2_0-GGUF)
(Qwen3 architecture, ternary weights with a scale per group of 128; revision `666db98`,
624 576 416 bytes, sha256 `45c53aea…5bd9`). Both engines load **the same file**:
llama.cpp runs its TQ2_0 kernels on it; trit imports it at load time and repacks the
ternary tensors into its own 2-bit layout. The file stores the 196 projections in TQ2_0
(347 MiB) and the token table, which is also the tied output head, in Q6_K (243 MiB).
trit finds every 128-group of that table ternary and packs it to 2 bits as well, so it
holds 436 MiB of weights against llama.cpp's 590 MiB, and its output head reads about a
third of the bytes per decoded token. Part of trit's decode advantage is therefore this
format choice rather than faster kernels; the perplexity check below shows whether it
costs accuracy.

**Prefill (`ppN`)**: N prompt tokens processed from an empty context; tok/s = N / time.
**Decode (`tgN`)**: N tokens generated one at a time; tok/s = N / time.

| | trit | llama.cpp |
|---|---|---|
| prefill | `trit bench -m M -t T --prompt-tokens N --gen-tokens G --no-kernels` | `llama-bench -m M -t T -p N -n 0 -r 1 -o jsonl` |
| decode | the same `trit bench` process: greedy generation of G tokens after the N-token prompt | `llama-bench -m M -t T -p 0 -n G -d N -r 1 -o jsonl` |
| KV cache | f16 (default) | f16 (default) |

Both engines see the same thread count, the same model file and the same context depth:
`trit bench` decodes after its prompt, so llama.cpp is given the same depth with `-d N`
(llama-bench's own default decodes from an empty context, which flatters it slightly;
`--no-depth` restores it). Each process yields one measurement (`-r 1`), so every sample
of both engines is an independent process start.

Known asymmetries of the measurement itself, all of which favour llama.cpp:

* llama-bench runs an untimed warm-up pass in every process; `trit bench` does not, so
  trit's prefill includes thread-pool start-up and the first use of its buffers.
* With `--trit-model x.trit` the weights are memory-mapped and the first prefill also
  maps them in; with the GGUF they were already written to memory at load. Compare
  prefill on the GGUF.
* trit's decode time includes greedy sampling over the 151 669-token vocabulary
  (well under 1% of a token's time).

## Methodology

**Interleaving.** A machine drifts during a benchmark: turbo budgets run out, the chip
warms up, background jobs come and go. Running all trit runs and then all llama.cpp runs
would credit that drift to one engine. `compare.sh` alternates the engines for every
thread count and every repetition in ABBA order (trit-llama, then llama-trit, ...), so a
slow drift costs both the same and a burst of background load is as likely to hit one
as the other. The load average at each run is stored in `samples.csv`.

**Best and median.** Interference only ever makes a run slower, never faster, so the
fastest of R runs (*best*) is the closest estimate of what the hardware does with that
engine, and is the number to compare engines by on a quiet machine. The *median* is the
typical run and is robust to one outlier. Both are reported with the ratio
trit / llama.cpp (above 1: trit is faster) and the *spread* (best − worst) / median of
each engine. A claim should hold for both the best and the median ratio; a spread above
a few percent means the machine was not quiet and the run should be repeated.

**Hardware notes.**

* *Quiet machine.* Close browsers, IDEs, indexers and builds; `uptime` should show a load
  average well below the core count (`compare.sh` warns above `nproc / 4`). Decode is
  bound by memory bandwidth, so memory-heavy neighbours hurt even when CPUs are idle.
* *Frequency scaling.* Use the performance governor
  (`sudo cpupower frequency-set -g performance`). For the most stable numbers disable
  turbo (`echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo`, or
  `echo 0 | sudo tee /sys/devices/system/cpu/cpufreq/boost` on AMD); with turbo on,
  interleaving still keeps the comparison fair, but absolute numbers move. Laptops: on
  AC power, performance profile.
* *Pinning threads.* `--pin` runs every process under `taskset -c 0-(T-1)`, so both
  engines get the same CPUs. With SMT, CPUs 0 and 1 may be the two hyper-threads of one
  core (`lscpu -e` shows the CORE column); to use one CPU per physical core, pin the
  whole script instead, e.g. `taskset -c 0,2,4,6 scripts/bench/compare.sh -t "1 2 4" ...`.
  On hybrid CPUs (P- and E-cores) pin to P-cores: both engines synchronise their threads
  many times per token, so one thread on an E-core slows everybody.
* *Virtual machines.* vCPUs share physical cores with other tenants, `cpufreq` is usually
  not exposed and burstable instances are throttled once their credits run out. Watch
  the steal time (`st` in `vmstat 1`); prefer dedicated or bare-metal hosts for numbers
  you publish. Spin-waiting thread pools (both engines use one) degrade sharply when
  their threads are descheduled, so an oversubscribed machine measures scheduling luck
  rather than kernels.

## Quality check: perplexity

`--ppl FILE` measures the perplexity of both engines on the same text with the same
scoring, as a guard against speed bought with accuracy.

`trit perplexity --seq-len L --batch-size 1` cuts the token stream into windows of L+1
tokens every L tokens and scores **every** position of each window (contexts of 1 to L
tokens), without a BOS token. llama-perplexity's default is different (it scores only the
second half of each window, so every scored token has at least L/2 tokens of context),
which gives lower numbers that cannot be compared. Its strided mode, `--ppl-stride S`,
scores the last S positions of windows of n_ctx tokens taken every S tokens: with
n_ctx = L+1 and S = L this is exactly trit's scheme. The tool adds S/2 to `-c` and pads
the context to a multiple of 256, so `compare.sh` passes
`-c L+1-L/2 -b L+1-L/2 --ppl-stride L` with L+1 a multiple of 256 (default L = 255) and
checks the context llama.cpp reports. Both scored-token counts are printed.

Remaining differences, documented rather than hidden:

* Each engine tokenizes the text itself (trit with the tokenizer it extracts from the
  GGUF, verified token-for-token against the reference `tokenizer.json`); the report
  shows both scored-token counts.
* Arithmetic differs: trit quantises activations to int8 per block of 128, llama.cpp's
  TQ2_0 dot product uses q8_K blocks of 256; attention precision and summation order
  differ too. A difference of a fraction of a percent is expected; more means a bug.
* llama-perplexity's strided mode substitutes BOS only after a window is evaluated, so it
  has no effect (Qwen3 does not add BOS anyway).

## Results

> **Provisional.** Measured on a shared 4-vCPU VM while other jobs (compilers, test
> suites, an inference server) kept the load average at 15–28, four to seven times the
> core count, with a spike above 1000. Under that oversubscription the multi-threaded
> rows measure how each engine's thread pool copes with losing its CPUs, not its
> kernels, and every spread is far above the few percent of a quiet machine. The table
> shows the format of the report and will be replaced by a run on a quiet machine.

**Setup.** Intel Xeon @ 2.10 GHz (AVX2, AVX-VNNI, AVX-512 VNNI, AMX), 4 vCPUs under
KVM without cpufreq, 15.7 GiB, Linux 6.18 (Ubuntu 24.04). trit 0.3.0 built from
`dbb3250` (`cargo build --release`); llama.cpp `d264076` (GCC 13.3, Release,
`GGML_NATIVE=ON`, OpenMP); the TQ2_0 GGUF above (sha256 `45c53aea…5bd9`) for both.
Prefill and decode were shortened from the defaults to 64 and 32 tokens so that the
run could finish: on this machine a single 4-thread llama.cpp decode of 128 tokens took
more than ten minutes.

```bash
scripts/bench/compare.sh --llama ../llama.cpp --model models/Ternary-Bonsai-1.7B-TQ2_0.gguf \
    -r 5 -t "1 2 4" -p 64 -n 32 --ppl models/wiki.test.raw --ppl-chunks 10
```

Speed (tok/s; ratio above 1: trit is faster; spread = (best − worst) / median):

| threads | test | trit best | trit median | llama.cpp best | llama.cpp median | trit/llama best | trit/llama median | spread trit / llama | runs |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | pp64 | 34.82 | 25.36 | 24.39 | 19.61 | **1.43×** | 1.29× | 59% / 47% | 5 / 5 |
| 1 | tg32 | 11.47 | 9.00 | 7.04 | 5.83 | **1.63×** | 1.54× | 32% / 35% | 5 / 5 |
| 2 | pp64 | 28.98 | 23.43 | 15.89 | 11.42 | **1.82×** | 2.05× | 58% / 78% | 5 / 5 |
| 2 | tg32 | 10.22 | 9.29 | 1.48 | 1.29 | **6.91×** | 7.20× | 55% / 65% | 5 / 5 |
| 4 | pp64 | 24.99 | 17.70 | 7.36 | 5.66 | **3.40×** | 3.13× | 52% / 78% | 5 / 5 |
| 4 | tg32 | 8.58 | 6.44 | 0.10 | 0.08 | **85.80×** | 80.50× | 51% / 38% | 5 / 5 |

Perplexity on the first 10 windows of WikiText-2 `wiki.test.raw` (255 scored tokens
each, contexts 1–255, no BOS), 4 threads:

| engine | command | scored tokens | perplexity |
|---|---|---:|---:|
| trit | `perplexity --seq-len 255 --batch-size 1 --max-batches 10` | 2550 | 29.845 |
| llama.cpp | `llama-perplexity -c 129 -b 129 --ppl-stride 255 --chunks 10` (context 256) | 2550 | 29.865 |

How to read this run:

* **Only the 1-thread rows compare the engines**, and even they have spreads of 30–60%.
  There trit decodes 1.63× (best) / 1.54× (median) faster than llama.cpp, which matches
  the changelog's figure (13.3 vs 8.2 tok/s, 1.62×, on a 2.30 GHz Xeon, measured with
  earlier ad-hoc scripts that let llama.cpp decode from an empty context), and prefills
  1.43× / 1.29× faster, more than the changelog's 1.10× (32.6 vs 29.5 tok/s at 128
  tokens); with this much noise the prefill difference is not established.
* **The 2- and 4-thread rows are not a kernel comparison** and must not be quoted as
  speed-ups. llama.cpp's best decode falls from 7.0 tok/s on one thread to 1.5 on two and
  0.1 on four, which no kernel does: its OpenMP threads wait for each other at every
  operation, and on an oversubscribed machine the thread they wait for is usually not
  running. trit's pool degrades far less under the same contention (best decode 11.5,
  10.2 and 8.6 tok/s on 1, 2 and 4 threads), which is a real property, but a different
  one from the speed of its kernels.
* **Perplexity agrees to 0.07%** (29.845 against 29.865 over the same 2550 tokens), so
  repacking the Q6_K token table to 2 bits and trit's activation quantisation cost no
  measurable accuracy on this text.

The numbers to quote come from a quiet machine with the defaults (128-token prefill and
decode, 5 runs, 20 perplexity windows), i.e. the three commands at the top of this page.

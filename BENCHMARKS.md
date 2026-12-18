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

Two runs on 18 December 2026, one after the other on the same otherwise idle machine, both
with the defaults of the commands at the top of this page: 128-token prefill and decode,
threads 1, 2 and 4, no pinning. The first had 5 runs per engine and thread count and the
perplexity check, the second 10 runs and no perplexity. Their reports, environments, every
sample with its load average, and summaries are committed in
[`docs/bench/2026-12-18-quiet-r10/`](docs/bench/2026-12-18-quiet-r10/) and
[`docs/bench/2026-12-18-quiet-r5/`](docs/bench/2026-12-18-quiet-r5/);
`compare.sh --summarize DIR` recomputes a table from a `samples.csv`. Prefill was measured
again that evening, after the changes of `d3f5a53`: see
[Prefill after the thread-scaling work](#prefill-after-the-thread-scaling-work).

**Setup.** Intel Xeon @ 2.10 GHz (AVX2, AVX-VNNI, AVX-512 VNNI, AMX), 4 vCPUs under KVM
without cpufreq, 15.7 GiB, Linux 6.18 (Ubuntu 24.04): a cloud VM on a host shared with
other tenants. Before the start `vmstat` showed it idle with no steal time, and nothing
else ran during the runs: the one-minute load average, 0.6 at the start of the first run,
2.0 at the start of the second (the first run's tail, 30 s after it ended, so `compare.sh`
warned of it) and 0.9–2.5 with the samples, is the benchmark's own threads. trit 0.3.0
built from `cb6ac3d` (`cargo build --release`); llama.cpp `d264076` (GCC 13.3, Release,
`GGML_NATIVE=ON`, OpenMP); the TQ2_0 GGUF above (sha256 `45c53aea…5bd9`) for both.

```bash
# 12:23 UTC: 5 runs and the perplexity check
scripts/bench/compare.sh --llama ../llama.cpp --model models/Ternary-Bonsai-1.7B-TQ2_0.gguf \
    --ppl models/wiki.test.raw --ppl-chunks 20
# 12:35 UTC: 10 runs, the table below
scripts/bench/compare.sh --llama ../llama.cpp --model models/Ternary-Bonsai-1.7B-TQ2_0.gguf -r 10
```

Speed, 10 runs per engine and thread count (tok/s; ratio above 1: trit is faster;
spread = (best − worst) / median):

| threads | test | trit best | trit median | llama.cpp best | llama.cpp median | trit/llama best | trit/llama median | spread trit / llama | runs |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | pp128 | 47.31 | 40.92 | 33.99 | 29.32 | **1.39×** | 1.40× | 35% / 23% | 10 / 10 |
| 1 | tg128 | 14.74 | 13.76 | 8.63 | 8.01 | **1.71×** | 1.72× | 14% / 13% | 10 / 10 |
| 2 | pp128 | 72.03 | 62.09 | 64.48 | 55.27 | **1.12×** | 1.12× | 36% / 56% | 10 / 10 |
| 2 | tg128 | 23.39 | 22.51 | 14.85 | 14.02 | **1.58×** | 1.61× | 11% / 13% | 10 / 10 |
| 4 | pp128 | 143.27 | 126.39 | 116.31 | 107.53 | **1.23×** | 1.18× | 41% / 26% | 10 / 10 |
| 4 | tg128 | 40.86 | 38.77 | 25.07 | 23.69 | **1.63×** | 1.64× | 19% / 11% | 10 / 10 |

The 5-run table, in its [report](docs/bench/2026-12-18-quiet-r5/report.md), has median
ratios of 1.41×, 1.17× and 1.03× for prefill on 1, 2 and 4 threads (best 1.39×, 1.10×,
1.18×) and 1.77×, 1.68× and 1.59× for decode (best 1.78×, 1.64×, 1.66×).

**Paired ratios.** Every repetition runs the two engines back to back, so the ratio
trit / llama.cpp of the two runs of one repetition compares runs made under the same
conditions. Median [lowest, highest] over the repetitions, and in how many of them trit
was faster:

| test | threads | 10 runs | trit faster | 5 runs | trit faster |
|---|---:|---|---:|---|---:|
| pp128 | 1 | 1.39× [1.11, 1.67] | 10 of 10 | 1.33× [1.25, 1.50] | 5 of 5 |
| pp128 | 2 | 1.17× [0.94, 1.48] | 9 of 10 | 1.17× [1.08, 1.23] | 5 of 5 |
| pp128 | 4 | 1.14× [0.94, 1.52] | 9 of 10 | 1.11× [1.03, 1.40] | 5 of 5 |
| tg128 | 1 | 1.71× [1.61, 1.78] | 10 of 10 | 1.76× [1.70, 1.85] | 5 of 5 |
| tg128 | 2 | 1.60× [1.52, 1.74] | 10 of 10 | 1.63× [1.53, 1.80] | 5 of 5 |
| tg128 | 4 | 1.59× [1.42, 1.72] | 10 of 10 | 1.64× [1.59, 1.69] | 5 of 5 |

Perplexity on the first 20 windows of WikiText-2 `wiki.test.raw` (255 scored tokens
each, contexts 1–255, no BOS), 4 threads, from the 5-run report:

| engine | command | scored tokens | perplexity |
|---|---|---:|---:|
| trit | `perplexity --seq-len 255 --batch-size 1 --max-batches 20` | 5100 | 33.475 |
| llama.cpp | `llama-perplexity -c 129 -b 129 --ppl-stride 255 --chunks 20` (context 256) | 5100 | 33.4712 |

How to read these runs:

* **Decode: trit is 1.6–1.8× as fast as llama.cpp at every thread count** and was faster
  in every one of the 45 pairs of runs (30 in the 10-run, 15 in the 5-run; pair ratios
  1.42–1.85×): median ratio 1.72×, 1.61× and 1.64× on 1, 2 and 4 threads in the 10-run,
  best 1.71×, 1.58× and 1.63× (the 5-run's are above). Part of this lead is the 2-bit
  output head rather than faster kernels (see [What is measured](#what-is-measured)):
  trit's head reads about a third of the bytes of llama.cpp's Q6_K head per decoded token.
* **Prefill: trit is ahead on the median at every thread count**, 1.40× on one thread and
  1.12× and 1.18× on two and four (best 1.39×, 1.12× and 1.23×), but on 2 and 4 threads
  single pairs went either way: in the 10-run, one pair in ten favoured llama.cpp at each
  (0.94×), and the 5-run table's 4-thread median ratio was only 1.03×. The 1-thread lead
  is clear; the multi-thread lead holds on the median but is small next to the noise.
  After the prefill changes of `d3f5a53` every pair went to trit (below).
* **The spreads, 10–56% over the two runs, are far above the few percent this page asks
  of a quiet machine.** Nothing else ran on the VM and it had no steal time, so the noise
  comes from outside it: the vCPUs share physical cores, caches and memory bandwidth with
  other tenants of the host, which steal time does not show and which cannot be quieted
  from inside. The noise mostly hits both runs of a pair together (in every row the two
  engines' speeds rise and fall together over the repetitions, correlation 0.4–0.97), so a
  ratio within a pair varies less than a ratio between runs made at different times; this
  is what the ABBA pairing absorbs. The two runs agree to within 0.07 on every decode ratio
  and within 0.06 on the paired prefill medians. A dedicated or bare-metal host would
  tighten all of these figures.
* **Perplexity agrees to 0.01%** (33.475 against 33.4712 over the same 5100 tokens), so
  packing the Q6_K token table to 2 bits and trit's activation quantisation cost no
  measurable accuracy on this text.

These runs replace a provisional one (trit `dbb3250`, 64-token prefill, 32-token decode)
on the same kind of VM while compilers and test suites kept its load average at 15–28:
there the 2- and 4-thread rows (llama.cpp's decode fell to 0.1 tok/s on 4 threads)
measured how each engine's spinning threads coped with losing their CPUs, not their
kernels.

### Prefill after the thread-scaling work

Two more 10-run comparisons in the evening of 18 December 2026, one after the other on the
same idle machine, with the defaults above (128-token prefill and decode, threads 1, 2
and 4, no pinning): at 20:26 UTC trit built from `d3f5a53`, which reuses activation
buffers across the layers of a forward pass and gives batch matmul tasks whole 64-byte
cache lines of output ([changelog](docs/changelog/0.3-performance.md#decode-and-prefill));
at 20:43 UTC, for reference, the very binary of the runs above (sha256 `02d68b96…`).
The load average was 0.3 at the start of the first run, 2.3 at the start of the second
(the first run's tail, so `compare.sh` warned of it) and 0.6–2.6 with the samples. The raw
files are in [`docs/bench/2026-12-18-prefill-r10/`](docs/bench/2026-12-18-prefill-r10/) and
[`docs/bench/2026-12-18-prefill-base-r10/`](docs/bench/2026-12-18-prefill-base-r10/).
The first `env.md` gives the source commit as unknown because the binary was passed with
`--trit` from outside the checkout; its sha256 `ed18bf11…` is that of
`cargo build --release` at `d3f5a53`.

```bash
scripts/bench/compare.sh --llama ../llama.cpp --model models/Ternary-Bonsai-1.7B-TQ2_0.gguf \
    -r 10 --trit target/release/trit     # d3f5a53, then the cb6ac3d binary the same way
```

`d3f5a53`, 10 runs per engine and thread count (tok/s; spread as above):

| threads | test | trit best | trit median | llama.cpp best | llama.cpp median | trit/llama best | trit/llama median | spread trit / llama | runs |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | pp128 | 50.96 | 43.84 | 31.87 | 30.51 | **1.60×** | 1.44× | 27% / 8% | 10 / 10 |
| 1 | tg128 | 16.08 | 15.21 | 8.31 | 7.99 | **1.94×** | 1.90× | 18% / 9% | 10 / 10 |
| 2 | pp128 | 82.65 | 79.28 | 63.06 | 59.48 | **1.31×** | 1.33× | 25% / 15% | 10 / 10 |
| 2 | tg128 | 24.52 | 23.46 | 14.64 | 13.77 | **1.67×** | 1.70× | 9% / 9% | 10 / 10 |
| 4 | pp128 | 141.90 | 138.29 | 130.50 | 113.56 | **1.09×** | 1.22× | 18% / 34% | 10 / 10 |
| 4 | tg128 | 41.49 | 39.55 | 25.74 | 24.44 | **1.61×** | 1.62× | 18% / 24% | 10 / 10 |

Paired ratios trit / llama.cpp, median [lowest, highest] over the repetitions. trit was
faster in every pair of both evening runs:

| test | threads | `d3f5a53` | `cb6ac3d` binary, evening | `cb6ac3d`, morning (above) |
|---|---:|---|---|---|
| pp128 | 1 | 1.46× [1.28, 1.63] | 1.32× [1.21, 1.45] | 1.39× [1.11, 1.67] |
| pp128 | 2 | 1.34× [1.15, 1.45] | 1.10× [1.04, 1.17] | 1.17× [0.94, 1.48] |
| pp128 | 4 | 1.20× [1.09, 1.38] | 1.14× [1.02, 1.20] | 1.14× [0.94, 1.52] |
| tg128 | 1 | 1.92× [1.71, 2.05] | 1.89× [1.76, 2.11] | 1.71× [1.61, 1.78] |
| tg128 | 2 | 1.68× [1.65, 1.81] | 1.62× [1.56, 1.70] | 1.60× [1.52, 1.74] |
| tg128 | 4 | 1.62× [1.40, 1.91] | 1.58× [1.44, 1.74] | 1.59× [1.42, 1.72] |

**trit against trit.** Right after, the two binaries ran alternately (ABBA, a cold process
per run: `trit bench --no-kernels` with 128 prompt and 128 generated tokens, and with 512
and 1) for 6 rounds; every sample is in `trit-ab.csv` of the first directory (label A:
the `cb6ac3d` binary, B: `d3f5a53`). Paired median `d3f5a53` / `cb6ac3d` [lowest,
highest] and the rounds `d3f5a53` won:

| test | 1 thread | 2 threads | 4 threads |
|---|---|---|---|
| prefill 128 | 1.05× [1.02, 1.19], 6 of 6 | 1.02× [0.96, 1.07], 4 of 6 | 1.14× [1.05, 1.18], 6 of 6 |
| prefill 512 | 1.11× [1.01, 1.19], 6 of 6 | 1.13× [1.11, 1.20], 6 of 6 | 1.20× [1.16, 1.29], 6 of 6 |
| decode 128 | 0.99× [0.95, 1.01], 2 of 6 | 0.99× [0.97, 1.07], 3 of 6 | 1.01× [0.97, 1.03], 4 of 6 |

* **Prefill got faster, most on 4 threads and on long prompts**: 1.14× and 1.20× for 128
  and 512 tokens, in every round of the alternated runs. The two `compare.sh` runs do not
  measure the change: they ran one after the other, not alternated, so the host's drift
  between them counts as much as the build. On 4 threads trit's prefill medians in them
  were 138.29 and 138.24 tok/s, where the alternated runs give 1.14×; on 2 threads the
  `cb6ac3d` binary's median was 68.25 tok/s in its run and 78.70 in the alternated runs
  right after it. In each of them every pair of runs went to trit.
* **The thread-scaling gap narrowed but did not close.** In the interleaved runs trit's
  prefill grew ×3.15 from 1 to 4 threads at 128 tokens (×2.90 before) and ×3.24 at 512
  (×2.94); llama.cpp's grew ×3.7 per repetition in both comparisons. The comparisons
  alone do not resolve the change: trit's ×3.13 there with `d3f5a53` and ×3.27 with the
  older binary lie within the repetitions' range (2.6–3.6).
* **Decode did not change** (0.99–1.01× against the older binary). Its ratios to
  llama.cpp, 1.58–1.92× in the evening against 1.59–1.71× in the morning, moved with the
  host: the same binary gave both.

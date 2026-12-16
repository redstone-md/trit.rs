#!/usr/bin/env bash
# compare.sh: interleaved speed (and optional perplexity) comparison of trit and llama.cpp
# on the same GGUF model. Methodology and reference results: BENCHMARKS.md.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/bench/compare.sh --llama DIR --model FILE [options]
       scripts/bench/compare.sh --summarize DIR [--csv]

Runs `trit bench --no-kernels` and `llama-bench` alternately (ABBA order) R times
per thread count and reports the best and the median tok/s of each engine and the
trit/llama.cpp ratio for prefill (ppN) and decode (tgN).

Engines and model:
  --trit BIN          trit binary (default: target/release/trit of this checkout)
  --trit-src DIR      trit source checkout whose commit is recorded
                      (default: the checkout holding the trit binary, if any)
  --llama DIR         llama.cpp checkout, build dir or bin dir containing llama-bench
  --model FILE        GGUF model, used by llama.cpp and (unless --trit-model) by trit
  --trit-model FILE   model for trit instead, e.g. a .trit converted from the GGUF

Speed:
  -t, --threads LIST  thread counts, e.g. "1 2 4" (default: powers of two up to nproc, and nproc)
  -p, --prompt N      prefill tokens (default: 128)
  -n, --gen N         decode tokens (default: 128)
  -r, --reps R        runs per engine and thread count (default: 5)
  --no-depth          llama.cpp decodes from an empty context (llama-bench default) instead
                      of after the N prompt tokens, as trit does
  --pin               pin every run to CPUs 0..T-1 with taskset
  --trit-args "..."   extra arguments for `trit bench`
  --llama-args "..."  extra arguments for `llama-bench`
  --no-speed          skip the speed comparison (with --ppl: perplexity only)

Quality:
  --ppl FILE          also compare perplexity on a text file (e.g. wiki.test.raw)
  --ppl-ctx L         scored window: trit --seq-len L; L+1 must be a multiple of 256 (default: 255)
  --ppl-chunks K      number of windows (default: every full window of the file)
  --ppl-threads T     threads for the perplexity runs (default: the largest of --threads)

Output:
  --out DIR           result directory (default: bench-results/<UTC timestamp>)
  --csv               also print the summary as CSV
  --no-hash           do not sha256 the binaries and models
  --dry-run           print the commands instead of running them
  --summarize DIR     re-print the summary of an earlier run from DIR/samples.csv
EOF
}

die() { echo "compare.sh: $*" >&2; exit 1; }
warn() { echo "compare.sh: warning: $*" >&2; }
log() { echo "[$(date -u +%H:%M:%S)] $*" >&2; }

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(git -C "$script_dir" rev-parse --show-toplevel 2>/dev/null || (cd "$script_dir/../.." && pwd))
trit_bin=$repo_root/target/release/trit
trit_src='' llama_dir='' model='' trit_model='' threads=''
prompt=128 gen=128 reps=5 depth=1 pin=0 speed=1
out='' csv=0 hash=1 dry=0 summarize_dir=''
ppl_text='' ppl_ctx=255 ppl_chunks='' ppl_threads=''
trit_extra=() llama_extra=()

while [ $# -gt 0 ]; do
    case $1 in
        --trit) trit_bin=$2; shift ;;
        --trit-src) trit_src=$2; shift ;;
        --llama) llama_dir=$2; shift ;;
        --model) model=$2; shift ;;
        --trit-model) trit_model=$2; shift ;;
        -t | --threads) threads=$2; shift ;;
        -p | --prompt) prompt=$2; shift ;;
        -n | --gen) gen=$2; shift ;;
        -r | --reps) reps=$2; shift ;;
        --no-depth) depth=0 ;;
        --pin) pin=1 ;;
        --trit-args) read -ra trit_extra <<<"$2"; shift ;;
        --llama-args) read -ra llama_extra <<<"$2"; shift ;;
        --no-speed) speed=0 ;;
        --ppl) ppl_text=$2; shift ;;
        --ppl-ctx) ppl_ctx=$2; shift ;;
        --ppl-chunks) ppl_chunks=$2; shift ;;
        --ppl-threads) ppl_threads=$2; shift ;;
        --out) out=$2; shift ;;
        --csv) csv=1 ;;
        --no-hash) hash=0 ;;
        --dry-run) dry=1 ;;
        --summarize) summarize_dir=$2; shift ;;
        -h | --help) usage; exit 0 ;;
        *) usage >&2; die "unknown argument: $1" ;;
    esac
    shift
done

is_uint() { [[ $1 =~ ^[0-9]+$ ]]; }
positive() { [[ $1 =~ ^[1-9][0-9]*$ ]]; }

# ---------------------------------------------------------------- statistics

# stats: sorted-numeric stdin -> "count best median min" (tok/s: best = max).
stats() {
    sort -g | awk '{ v[NR] = $1 }
        END {
            if (NR == 0) { print "0 NA NA NA"; exit }
            med = (NR % 2) ? v[(NR + 1) / 2] : (v[NR / 2] + v[NR / 2 + 1]) / 2
            printf "%d %.2f %.2f %.2f\n", NR, v[NR], med, v[1]
        }'
}

# samples_of <csv> <engine> <threads> <test>: the valid tok/s samples of one cell.
samples_of() {
    awk -F, -v e="$2" -v t="$3" -v s="$4" \
        'NR > 1 && $1 == e && $2 == t && $3 == s && $6 != "NA" { print $6 }' "$1"
}

# ratio a b [suffix]: a/b with two decimals and the suffix, or NA.
ratio() { awk -v a="$1" -v b="$2" -v x="${3:-}" 'BEGIN { if (a == "NA" || b == "NA" || b == 0) print "NA"; else printf "%.2f%s", a / b, x }'; }

# spread best median min: (best - min) / median in percent.
spread() { awk -v b="$1" -v m="$2" -v l="$3" 'BEGIN { if (m == "NA" || m == 0) print "NA"; else printf "%.0f%%", 100 * (b - l) / m }'; }

# summarize <dir>: writes <dir>/summary.md and <dir>/summary.csv from <dir>/samples.csv.
summarize() {
    local dir=$1 t test n1 b1 m1 l1 n2 b2 m2 l2
    local samples=$dir/samples.csv
    [ -s "$samples" ] || die "no samples in $samples"
    {
        echo "| threads | test | trit best | trit median | llama.cpp best | llama.cpp median | trit/llama best | trit/llama median | spread trit / llama | runs |"
        echo "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    } >"$dir/summary.md"
    echo "threads,test,runs_trit,trit_best,trit_median,trit_min,runs_llama,llama_best,llama_median,llama_min,ratio_best,ratio_median" >"$dir/summary.csv"
    # shellcheck disable=SC2013 # one word per line
    for t in $(awk -F, 'NR > 1 { print $2 }' "$samples" | sort -nu); do
        # shellcheck disable=SC2013
        for test in $(awk -F, -v t="$t" 'NR > 1 && $2 == t { print $3 }' "$samples" | sort -u); do
            read -r n1 b1 m1 l1 < <(samples_of "$samples" trit "$t" "$test" | stats)
            read -r n2 b2 m2 l2 < <(samples_of "$samples" llama "$t" "$test" | stats)
            printf '| %s | %s | %s | %s | %s | %s | **%s** | %s | %s / %s | %s / %s |\n' \
                "$t" "$test" "$b1" "$m1" "$b2" "$m2" "$(ratio "$b1" "$b2" ×)" "$(ratio "$m1" "$m2" ×)" \
                "$(spread "$b1" "$m1" "$l1")" "$(spread "$b2" "$m2" "$l2")" "$n1" "$n2" >>"$dir/summary.md"
            echo "$t,$test,$n1,$b1,$m1,$l1,$n2,$b2,$m2,$l2,$(ratio "$b1" "$b2"),$(ratio "$m1" "$m2")" >>"$dir/summary.csv"
        done
    done
}

if [ -n "$summarize_dir" ]; then
    summarize "$summarize_dir"
    cat "$summarize_dir/summary.md"
    if [ "$csv" = 1 ]; then echo; cat "$summarize_dir/summary.csv"; fi
    exit 0
fi

# ---------------------------------------------------------------- validation

[ -n "$llama_dir" ] || die "--llama DIR is required (see --help)"
[ -n "$model" ] || die "--model FILE is required (see --help)"
for d in "$llama_dir" "$llama_dir/bin" "$llama_dir/build/bin"; do
    if [ -x "$d/llama-bench" ]; then llama_bin=$(cd "$d" && pwd); break; fi
done
[ -n "${llama_bin:-}" ] || die "no llama-bench under $llama_dir (looked in ., bin, build/bin)"
[ -x "$trit_bin" ] || die "trit binary not found: $trit_bin (build it or pass --trit)"
[ -f "$model" ] || die "model not found: $model"
trit_model=${trit_model:-$model}
[ -f "$trit_model" ] || die "trit model not found: $trit_model"
for v in "$prompt" "$gen" "$reps" "$ppl_ctx"; do positive "$v" || die "not a positive integer: $v"; done
[ -z "$ppl_chunks" ] || positive "$ppl_chunks" || die "--ppl-chunks: not a positive integer: $ppl_chunks"
[ -z "$ppl_threads" ] || positive "$ppl_threads" || die "--ppl-threads: not a positive integer: $ppl_threads"
[ -z "$ppl_text" ] || [ -f "$ppl_text" ] || die "perplexity text not found: $ppl_text"
[ "$pin" = 0 ] || command -v taskset >/dev/null || die "--pin needs taskset (util-linux)"

ncpu=$(getconf _NPROCESSORS_ONLN 2>/dev/null || nproc 2>/dev/null || echo 1)
if [ -z "$threads" ]; then
    t=1
    while [ "$t" -le "$ncpu" ]; do threads+="$t "; t=$((t * 2)); done
    [[ " $threads" == *" $ncpu "* ]] || threads+="$ncpu"
fi
read -ra thread_list <<<"$threads"
for t in "${thread_list[@]}"; do positive "$t" || die "bad thread count: $t"; done
[ "$pin" = 0 ] || for t in "${thread_list[@]}"; do [ "$t" -le "$ncpu" ] || die "--pin: $t threads > $ncpu CPUs"; done

out=${out:-bench-results/$(date -u +%Y%m%d-%H%M%S)}
mkdir -p "$out/logs"
out=$(cd "$out" && pwd)

# ---------------------------------------------------------------- environment

sha() { if [ "$hash" = 1 ]; then sha256sum "$1" 2>/dev/null | cut -c1-64 || shasum -a 256 "$1" | cut -c1-64; else echo "not computed"; fi; }
size_of() { stat -c %s "$1" 2>/dev/null || stat -f %z "$1"; }

# git_rev <dir>: short commit (+dirty) of the checkout containing <dir>, or nothing.
git_rev() {
    local rev
    rev=$(git -C "$1" rev-parse --short=12 HEAD 2>/dev/null) || return 0
    if [ -n "$(git -C "$1" status --porcelain --untracked-files=no 2>/dev/null)" ]; then rev+=" (dirty)"; fi
    echo "$rev"
}

cpu_flags() {
    local have f found=()
    have=$(grep -m1 -E '^(flags|Features)' /proc/cpuinfo 2>/dev/null | cut -d: -f2 || true)
    for f in avx2 fma f16c avx_vnni avx512f avx512bw avx512vl avx512_vnni avx512_bf16 amx_int8 asimd asimddp i8mm sve sve2; do
        [[ " $have " == *" $f "* ]] && found+=("$f")
    done
    echo "${found[*]:-unknown}"
}

record_env() {
    local cpu cores gov turbo mem os src
    cpu=$(lscpu 2>/dev/null | sed -n 's/^Model name: *//p' | head -1)
    cpu=${cpu:-$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)}
    cores=$(lscpu 2>/dev/null | awk -F: '/^Core\(s\) per socket/ { c = $2 } /^Socket\(s\)/ { s = $2 } /^Thread\(s\) per core/ { t = $2 }
        /^Hypervisor vendor/ { h = $2 } END { gsub(/ /, "", h); printf "%d cores x %d threads", c * s, t; if (h != "") printf ", hypervisor %s", h }')
    gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo "n/a (no cpufreq: typical of VMs)")
    turbo=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null || cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null || echo n/a)
    mem=$(awk '/^MemTotal/ { printf "%.1f GiB", $2 / 1048576 }' /proc/meminfo 2>/dev/null || echo unknown)
    os="$(uname -srm)"
    # shellcheck disable=SC1091
    [ -r /etc/os-release ] && os+=" ($(. /etc/os-release && echo "$PRETTY_NAME"))"
    src=${trit_src:-$(dirname "$trit_bin")}
    cat <<EOF
## Environment

- date: $(date -u +%Y-%m-%dT%H:%M:%SZ)
- os: $os
- cpu: $cpu, $ncpu logical CPUs ($cores)
- isa flags: $(cpu_flags)
- frequency governor: $gov; no_turbo/boost: $turbo
- memory: $mem
- load average at start: $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null || uptime)
- trit: $("$trit_bin" --version 2>&1 | head -1), source commit $(git_rev "$src" | grep . || echo "unknown (binary outside a git checkout; pass --trit-src)"), binary sha256 $(sha "$trit_bin")${TRIT_ISA:+, TRIT_ISA=$TRIT_ISA}
- llama.cpp: $("$llama_bin/llama-bench" --version 2>&1 | tr '\n' ' ' | sed 's/ *$//'); checkout $(git_rev "$llama_bin" | grep . || echo unknown)
- model (llama.cpp): $(basename "$model"), $(size_of "$model") bytes, sha256 $(sha "$model")
- model (trit): $(basename "$trit_model"), $(size_of "$trit_model") bytes$([ "$trit_model" = "$model" ] && echo " (same file)" || echo ", sha256 $(sha "$trit_model")")
- settings: prefill $prompt tokens, decode $gen tokens, $reps runs per engine, threads ${thread_list[*]}, llama.cpp decode depth $([ "$depth" = 1 ] && echo "$prompt (as trit)" || echo 0), pinning $([ "$pin" = 1 ] && echo "taskset 0..T-1" || echo off)${trit_extra[*]:+, trit args: ${trit_extra[*]}}${llama_extra[*]:+, llama-bench args: ${llama_extra[*]}}
EOF
}

# ---------------------------------------------------------------- runs

# run <log> <threads> cmd...: runs cmd (pinned with --pin), output in <log>.
run() {
    local logf=$1 t=$2
    shift 2
    local pre=()
    [ "$pin" = 1 ] && pre=(taskset -c "0-$((t - 1))")
    if [ "$dry" = 1 ]; then echo "${pre[*]:+${pre[*]} }$*"; return 0; fi
    ${pre[@]+"${pre[@]}"} "$@" >"$logf" 2>&1
}

# record <engine> <threads> <test> <rep> <tokens> <tok/s>: one line of samples.csv.
record() {
    [ "$dry" = 1 ] && return 0
    local v=${6:-NA}
    [ -n "$v" ] || v=NA
    [ "$v" = NA ] && warn "$1 $3 at $2 threads, run $4: no result (see $out/logs)"
    echo "$1,$2,$3,$4,${5:-NA},$v,$(cut -d' ' -f1 /proc/loadavg 2>/dev/null || echo NA)" >>"$out/samples.csv"
}

# json_num <key> <log>: a numeric field of the llama-bench jsonl line in <log>.
json_num() {
    { grep -h '^{.*"avg_ts"' "$2" || true; } | tail -1 | { grep -o "\"$1\": *[-0-9.eE+]*" || true; } | head -1 | sed 's/.*: *//'
}

trit_run() { # <rep> <threads>
    local logf="$out/logs/trit-t$2-r$1.log" ppn pp tgn tg
    run "$logf" "$2" "$trit_bin" bench -m "$trit_model" -t "$2" --prompt-tokens "$prompt" \
        --gen-tokens "$gen" --no-kernels ${trit_extra[@]+"${trit_extra[@]}"} || warn "trit exited with an error (see $logf)"
    [ "$dry" = 1 ] && return 0
    read -r ppn pp tgn tg < <(awk '/^[[:space:]]*prefill:/ { pn = $2; p = $(NF - 1) }
        /^[[:space:]]*decode:/ { dn = $2; d = $(NF - 1) } END { print pn "x", p "x", dn "x", d "x" }' "$logf")
    ppn=${ppn%x} pp=${pp%x} tgn=${tgn%x} tg=${tg%x}
    [ -z "$tgn" ] || [ "$tgn" = "$gen" ] || warn "trit decoded $tgn tokens instead of $gen (stop token?)"
    record trit "$2" "pp$prompt" "$1" "$ppn" "$pp"
    record trit "$2" "tg$gen" "$1" "$tgn" "$tg"
}

llama_run() { # <rep> <threads>
    local logf="$out/logs/llama-pp-t$2-r$1.log" d=0
    [ "$depth" = 1 ] && d=$prompt
    run "$logf" "$2" "$llama_bin/llama-bench" -m "$model" -t "$2" -p "$prompt" -n 0 -r 1 -o jsonl \
        ${llama_extra[@]+"${llama_extra[@]}"} || warn "llama-bench exited with an error (see $logf)"
    [ "$dry" = 1 ] || record llama "$2" "pp$prompt" "$1" "$(json_num n_prompt "$logf")" "$(json_num avg_ts "$logf")"
    logf="$out/logs/llama-tg-t$2-r$1.log"
    run "$logf" "$2" "$llama_bin/llama-bench" -m "$model" -t "$2" -p 0 -n "$gen" -d "$d" -r 1 -o jsonl \
        ${llama_extra[@]+"${llama_extra[@]}"} || warn "llama-bench exited with an error (see $logf)"
    [ "$dry" = 1 ] || record llama "$2" "tg$gen" "$1" "$(json_num n_gen "$logf")" "$(json_num avg_ts "$logf")"
}

speed_compare() {
    local rep j t
    [ "$dry" = 1 ] || echo "engine,threads,test,rep,tokens,tok_s,load1" >"$out/samples.csv"
    for rep in $(seq "$reps"); do
        for j in "${!thread_list[@]}"; do
            t=${thread_list[$j]}
            log "run $rep/$reps, $t threads"
            # ABBA: the engine that goes first alternates from run to run (and from one
            # thread count to the next), so slow drift of the machine hits both equally.
            if [ $(((rep + j) % 2)) = 1 ]; then trit_run "$rep" "$t"; llama_run "$rep" "$t"
            else llama_run "$rep" "$t"; trit_run "$rep" "$t"; fi
        done
    done
}

# ---------------------------------------------------------------- perplexity

# Both engines score windows of L+1 tokens taken every L tokens, predicting all L
# positions of each window from the tokens before them (contexts 1..L), with no BOS.
# trit: `perplexity --seq-len L --batch-size 1`; llama.cpp: strided mode, where
# --ppl-stride L adds L/2 to -c and the context must come out at exactly L+1.
ppl_compare() {
    local t=${ppl_threads:-${thread_list[${#thread_list[@]} - 1]}} c=$((ppl_ctx + 1 - ppl_ctx / 2)) ntok
    local tlog="$out/logs/ppl-trit.log" llog="$out/logs/ppl-llama.log"
    [ $(((ppl_ctx + 1) % 256)) = 0 ] || warn "--ppl-ctx $ppl_ctx: llama.cpp pads contexts to multiples of 256, windows may differ"
    if [ -z "$ppl_chunks" ]; then
        [ -x "$llama_bin/llama-tokenize" ] || die "--ppl needs --ppl-chunks or llama-tokenize in $llama_bin"
        ntok=$("$llama_bin/llama-tokenize" -m "$model" -f "$ppl_text" --ids --show-count --log-disable 2>/dev/null |
            sed -n 's/^Total number of tokens: *//p')
        is_uint "$ntok" || die "could not count the tokens of $ppl_text"
        # Full windows in both engines: trit fits (ntok-1)/L, llama.cpp (ntok-2)/L.
        ppl_chunks=$(((ntok - 2) / ppl_ctx))
        [ "$ppl_chunks" -gt 0 ] || die "$ppl_text is too short for --ppl-ctx $ppl_ctx"
    fi
    log "perplexity: $ppl_chunks windows of $ppl_ctx tokens, $t threads"
    run "$tlog" "$t" "$trit_bin" perplexity -m "$trit_model" --text "$ppl_text" --seq-len "$ppl_ctx" \
        --batch-size 1 --max-batches "$ppl_chunks" -t "$t" || warn "trit perplexity failed (see $tlog)"
    run "$llog" "$t" "$llama_bin/llama-perplexity" -m "$model" -f "$ppl_text" -c "$c" -b "$c" \
        --ppl-stride "$ppl_ctx" --chunks "$ppl_chunks" -t "$t" || warn "llama-perplexity failed (see $llog)"
    [ "$dry" = 1 ] && return 0
    local tt tp lc lw lp
    read -r tt _ tp < <(sed -n 's/^tokens: \([0-9]*\) | loss: \([-0-9.]*\) | perplexity: \([0-9.]*\).*/\1 \2 \3/p' "$tlog" | tail -1)
    read -r lc lw < <(sed -n 's/.*computing over \([0-9]*\) chunks, n_ctx=\([0-9]*\).*/\1 \2/p' "$llog" | tail -1)
    lp=$({ grep -o '\[[0-9]*\][0-9.]*' "$llog" || true; } | tail -1 | sed 's/.*\]//')
    [ "${lw:-0}" = $((ppl_ctx + 1)) ] || warn "llama.cpp used a context of ${lw:-?} tokens, not $((ppl_ctx + 1)): methodologies differ"
    {
        echo "## Perplexity"
        echo
        echo "Text: $(basename "$ppl_text") ($ppl_chunks windows of $ppl_ctx scored tokens, contexts 1..$ppl_ctx, no BOS), $t threads."
        echo
        echo "| engine | command | scored tokens | perplexity |"
        echo "|---|---|---:|---:|"
        echo "| trit | \`perplexity --seq-len $ppl_ctx --batch-size 1 --max-batches $ppl_chunks\` | ${tt:-NA} | ${tp:-NA} |"
        echo "| llama.cpp | \`llama-perplexity -c $c -b $c --ppl-stride $ppl_ctx --chunks $ppl_chunks\` (context ${lw:-?}) | $(( ${lc:-0} * ppl_ctx )) | ${lp:-NA} |"
        echo
        echo "Relative difference (trit / llama.cpp - 1): $(awk -v a="${tp:-NA}" -v b="${lp:-NA}" 'BEGIN { if (a == "NA" || b == "NA" || b == 0) print "NA"; else printf "%+.2f%%", 100 * (a / b - 1) }')"
    } >"$out/ppl.md"
}

# ---------------------------------------------------------------- main

if [ "$dry" = 0 ]; then
    load=$(cut -d' ' -f1 /proc/loadavg 2>/dev/null || echo 0)
    awk -v l="$load" -v n="$ncpu" 'BEGIN { exit !(l > n / 4) }' &&
        warn "load average $load on $ncpu CPUs: other processes are running, results will be noisy"
    record_env >"$out/env.md"
fi
[ "$speed" = 1 ] && speed_compare
[ -z "$ppl_text" ] || ppl_compare
[ "$dry" = 1 ] && exit 0
echo "- load average at end: $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null || uptime)" >>"$out/env.md"

{
    cat "$out/env.md"
    if [ "$speed" = 1 ]; then
        summarize "$out"
        echo
        echo "## Speed (tok/s; ratio > 1: trit is faster)"
        echo
        cat "$out/summary.md"
    fi
    [ ! -f "$out/ppl.md" ] || { echo; cat "$out/ppl.md"; }
} | tee "$out/report.md"
if [ "$csv" = 1 ] && [ "$speed" = 1 ]; then echo; cat "$out/summary.csv"; fi
log "results in $out"

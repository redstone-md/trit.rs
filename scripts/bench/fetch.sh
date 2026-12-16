#!/usr/bin/env bash
# fetch.sh: downloads the pinned reference inputs of scripts/bench/compare.sh and,
# optionally, builds llama.cpp at the pinned commit. See BENCHMARKS.md.
set -euo pipefail

# Ternary-Bonsai-1.7B (Qwen3 architecture, ternary weights with per-group scales) in
# llama.cpp's TQ2_0, a requantisation of prism-ml/Ternary-Bonsai-1.7B-gguf.
MODEL_URL=https://huggingface.co/ewchampion/Ternary-Bonsai-1.7B-TQ2_0-GGUF/resolve/666db9813c38d60775c36ebe99c977b3bd9dbf0b/Ternary-Bonsai-1.7B-TQ2_0.gguf
MODEL_FILE=Ternary-Bonsai-1.7B-TQ2_0.gguf
MODEL_SHA256=45c53aea7f5b5aec512e578c4b4fb784addd5c55fe55b7b284137ae764205bd9

# WikiText-2 (raw), the archive llama.cpp's own perplexity instructions point to.
WIKI_URL=https://huggingface.co/datasets/ggml-org/ci/resolve/927b3642933080f1b0e811e2f916e14c292992f9/wikitext-2-raw-v1.zip
WIKI_SHA256=ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11
WIKI_TEST_SHA256=173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08

LLAMA_REPO=https://github.com/ggml-org/llama.cpp
LLAMA_COMMIT=d2640767401fd480bd939b18209b460b57a648a4
LLAMA_TARGETS=(llama-bench llama-perplexity llama-tokenize)

usage() {
    cat <<EOF
Usage: scripts/bench/fetch.sh [--dir DIR] [--no-model] [--wikitext] [--llama DIR] [--build]

  --dir DIR      where downloads go (default: models)
  --no-model     skip the model ($MODEL_FILE, 596 MiB)
  --wikitext     also fetch WikiText-2 and extract DIR/wiki.test.raw (for --ppl)
  --llama DIR    clone llama.cpp at commit ${LLAMA_COMMIT:0:7} into DIR (or check out
                 that commit in an existing clone)
  --build        build ${LLAMA_TARGETS[*]} in DIR/build
                 (Release, GGML_NATIVE=ON: tuned for this CPU)

Every download is checked against a pinned sha256; a file already in place with the
right checksum is not downloaded again.
EOF
}

die() { echo "fetch.sh: $*" >&2; exit 1; }
log() { echo "fetch.sh: $*" >&2; }

dir=models model=1 wikitext=0 llama_dir='' build=0
while [ $# -gt 0 ]; do
    case $1 in
        --dir) dir=$2; shift ;;
        --no-model) model=0 ;;
        --wikitext) wikitext=1 ;;
        --llama) llama_dir=$2; shift ;;
        --build) build=1 ;;
        -h | --help) usage; exit 0 ;;
        *) usage >&2; die "unknown argument: $1" ;;
    esac
    shift
done
[ "$build" = 0 ] || [ -n "$llama_dir" ] || die "--build needs --llama DIR"

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -c1-64; }

# fetch <url> <file> <sha256>: download unless present, then verify.
fetch() {
    local url=$1 file=$2 want=$3
    if [ -f "$file" ] && [ "$(sha256 "$file")" = "$want" ]; then
        log "$file: present, sha256 ok"
        return 0
    fi
    log "downloading $url"
    if command -v curl >/dev/null; then
        curl -fL --retry 3 -C - -o "$file.part" "$url"
    else
        wget -c -O "$file.part" "$url"
    fi
    [ "$(sha256 "$file.part")" = "$want" ] || die "$file: sha256 mismatch (expected $want); kept as $file.part"
    mv "$file.part" "$file"
    log "$file: sha256 ok"
}

mkdir -p "$dir"
[ "$model" = 0 ] || fetch "$MODEL_URL" "$dir/$MODEL_FILE" "$MODEL_SHA256"

if [ "$wikitext" = 1 ]; then
    test_file=$dir/wiki.test.raw
    if [ -f "$test_file" ] && [ "$(sha256 "$test_file")" = "$WIKI_TEST_SHA256" ]; then
        log "$test_file: present, sha256 ok"
    else
        fetch "$WIKI_URL" "$dir/wikitext-2-raw-v1.zip" "$WIKI_SHA256"
        if command -v unzip >/dev/null; then
            unzip -p "$dir/wikitext-2-raw-v1.zip" wikitext-2-raw/wiki.test.raw >"$test_file"
        else
            python3 -I -c 'import sys, zipfile; sys.stdout.buffer.write(zipfile.ZipFile(sys.argv[1]).read("wikitext-2-raw/wiki.test.raw"))' \
                "$dir/wikitext-2-raw-v1.zip" >"$test_file"
        fi
        [ "$(sha256 "$test_file")" = "$WIKI_TEST_SHA256" ] || die "$test_file: sha256 mismatch"
        log "$test_file: sha256 ok"
    fi
fi

if [ -n "$llama_dir" ]; then
    if [ ! -d "$llama_dir/.git" ]; then
        log "cloning $LLAMA_REPO into $llama_dir"
        git clone --filter=blob:none "$LLAMA_REPO" "$llama_dir"
    fi
    if ! git -C "$llama_dir" cat-file -e "$LLAMA_COMMIT^{commit}" 2>/dev/null; then
        git -C "$llama_dir" fetch origin
    fi
    git -C "$llama_dir" checkout -q --detach "$LLAMA_COMMIT"
    log "llama.cpp at $(git -C "$llama_dir" rev-parse --short HEAD)"
    if [ "$build" = 1 ]; then
        jobs=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)
        cmake -S "$llama_dir" -B "$llama_dir/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON
        cmake --build "$llama_dir/build" --config Release -j "$jobs" --target "${LLAMA_TARGETS[@]}"
        log "binaries in $llama_dir/build/bin"
    fi
fi

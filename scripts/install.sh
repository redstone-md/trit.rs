#!/bin/sh
# install.sh: installs the `trit` binary on notebooks and fresh machines (Kaggle, Colab,
# Codespaces, a cloud VM). `usage` below says how; `sh install.sh --help` prints it.
set -eu

REPO=redstone-md/trit.rs
# Where the release files are; another location (a mirror, a test server) can stand in.
RELEASES=${TRIT_RELEASE_BASE:-https://github.com/$REPO/releases}
# Oldest glibc the Linux binaries run on (see .github/workflows/release.yml).
GLIBC_MIN=2.28
# Oldest Rust that builds trit (rust-version in Cargo.toml).
RUST_MIN=1.91

version=${TRIT_VERSION:-}
dir=${TRIT_INSTALL_DIR:-$HOME/.local/bin}
from_source=${TRIT_FROM_SOURCE:-}

say() { echo "install.sh: $*" >&2; }
die() { say "$*"; exit 1; }

usage() {
    cat << USAGE
Installs trit: the prebuilt binary of a GitHub release when there is one for this system
(checked against the release's SHA256SUMS), else a build from source with cargo, installing
Rust with rustup first when it is missing or too old.

  curl -fsSL https://raw.githubusercontent.com/$REPO/main/scripts/install.sh | sh
  curl -fsSL https://raw.githubusercontent.com/$REPO/main/scripts/install.sh | sh -s -- --dir /opt/bin

Options, also as environment variables:
  --version TAG  TRIT_VERSION        a release tag such as v0.3.0 (default: the latest
                                     release, or the main branch while there is none)
  --dir DIR      TRIT_INSTALL_DIR    where trit goes (default: ~/.local/bin)
  --source       TRIT_FROM_SOURCE=1  build from source even if a binary exists
USAGE
}

while [ $# -gt 0 ]; do
    case $1 in
        --version) [ $# -ge 2 ] || die "--version needs a tag"; version=$2; shift 2 ;;
        --dir) [ $# -ge 2 ] || die "--dir needs a directory"; dir=$2; shift 2 ;;
        --source) from_source=1; shift ;;
        -h | --help) usage; exit 0 ;;
        *) say "unknown option $1"; usage >&2; exit 1 ;;
    esac
done

# Download $1 into the file $2; fails (status 1) without leaving $2 if it cannot.
fetch() {
    if command -v curl > /dev/null 2>&1; then
        curl -fsSL --retry 3 -o "$2" "$1" || { rm -f "$2"; return 1; }
    elif command -v wget > /dev/null 2>&1; then
        wget -q -O "$2" "$1" || { rm -f "$2"; return 1; }
    else
        die "neither curl nor wget is installed"
    fi
}

sha256() {
    if command -v sha256sum > /dev/null 2>&1; then
        sha256sum "$1" | cut -d ' ' -f 1
    else
        shasum -a 256 "$1" | cut -d ' ' -f 1
    fi
}

# Whether version $1 (major.minor) is at least $2.
at_least() {
    [ "$(printf '%s\n%s\n' "$2" "$1" | sort -t . -k 1,1n -k 2,2n | head -n 1)" = "$2" ]
}

# The release target of this machine, or nothing when no binary fits it. A 32-bit system
# can run on a 64-bit kernel (uname then says x86_64 or aarch64) but not the binaries.
target() {
    [ "$(getconf LONG_BIT 2> /dev/null)" = 64 ] || return 0
    case $(uname -m) in
        x86_64 | amd64) arch=x86_64 ;;
        aarch64 | arm64) arch=aarch64 ;;
        *) return 0 ;;
    esac
    case $(uname -s) in
        Linux)
            glibc=$(getconf GNU_LIBC_VERSION 2> /dev/null | sed -n 's/^glibc \([0-9]*\.[0-9]*\).*/\1/p')
            if [ -n "$glibc" ] && at_least "$glibc" "$GLIBC_MIN"; then
                echo "$arch-unknown-linux-gnu"
            fi
            ;;
        Darwin) echo "$arch-apple-darwin" ;;
    esac
}

# Install the release binary for target $1 into $tmp/trit; fails if there is none.
prebuilt() {
    if [ -n "$version" ]; then base=$RELEASES/download/$version; else base=$RELEASES/latest/download; fi
    archive=trit-$1.tar.gz
    say "downloading $base/$archive"
    fetch "$base/$archive" "$tmp/$archive" || { say "no prebuilt binary for $1 ${version:-in the latest release}"; return 1; }
    fetch "$base/SHA256SUMS" "$tmp/SHA256SUMS" || die "the release has no SHA256SUMS: not installing an unchecked binary"
    expected=$(awk -v f="$archive" '$2 == f || $2 == "*" f { print $1 }' "$tmp/SHA256SUMS")
    actual=$(sha256 "$tmp/$archive")
    [ -n "$expected" ] || die "SHA256SUMS lists no $archive"
    [ "$expected" = "$actual" ] || die "checksum mismatch for $archive: expected $expected, got $actual"
    tar -xzf "$tmp/$archive" -C "$tmp" trit
    "$tmp/trit" --version > /dev/null 2>&1 || { say "the prebuilt binary for $1 does not run here"; return 1; }
}

# The tag of the latest release, from where $RELEASES/latest leads; nothing without one.
latest_tag() {
    if command -v curl > /dev/null 2>&1; then
        url=$(curl -fsSLI -o /dev/null -w '%{url_effective}' "$RELEASES/latest" 2> /dev/null || true)
    else
        url=$(wget -S --spider "$RELEASES/latest" 2>&1 | sed -n 's/^ *[Ll]ocation: *\([^ ]*\).*/\1/p' | tr -d '\r' | tail -n 1)
    fi
    case $url in */tag/?*) echo "${url##*/tag/}" ;; esac
}

# Install Rust with rustup (stable, minimal profile) into ~/.cargo.
rustup_install() {
    say "installing Rust (rustup, minimal profile) into ${CARGO_HOME:-$HOME/.cargo}"
    fetch https://sh.rustup.rs "$tmp/rustup.sh" || die "cannot download rustup"
    sh "$tmp/rustup.sh" -y --profile minimal --no-modify-path > /dev/null
    hash -r
}

# Build trit from source into $tmp/trit, installing Rust first if needed. A Rust older
# than trit needs is left as it is: the build takes rustup's stable toolchain instead.
source_build() {
    PATH=${CARGO_HOME:-$HOME/.cargo}/bin:$PATH
    command -v cargo > /dev/null 2>&1 || rustup_install
    cargo=cargo
    rust=$(rustc --version | sed -n 's/^rustc \([0-9]*\.[0-9]*\).*/\1/p')
    if ! at_least "$rust" "$RUST_MIN"; then
        say "Rust $rust is older than $RUST_MIN, which trit needs: building with rustup's stable toolchain"
        command -v rustup > /dev/null 2>&1 || rustup_install
        rustup toolchain install stable --profile minimal > /dev/null
        cargo="rustup run stable cargo"
    fi
    [ -n "$version" ] || version=$(latest_tag)
    tag=
    [ -z "$version" ] || tag="--tag $version"
    say "building trit ${version:-from the main branch} from source (a few minutes)"
    # shellcheck disable=SC2086 # $cargo and $tag are words to split.
    $cargo install --locked --quiet --git "https://github.com/$REPO" $tag tritlm --root "$tmp/root"
    mv "$tmp/root/bin/trit" "$tmp/trit"
}

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

t=$(target)
if [ -n "$from_source" ]; then
    source_build
elif [ -z "$t" ]; then
    say "no prebuilt binary for this system"
    source_build
elif ! prebuilt "$t"; then
    source_build
fi

mkdir -p "$dir"
cp "$tmp/trit" "$dir/trit.new"
chmod 755 "$dir/trit.new"
mv -f "$dir/trit.new" "$dir/trit"
installed=$("$dir/trit" --version) || die "$dir/trit does not run on this system"
say "installed $installed at $dir/trit"
case ":$PATH:" in
    *":$dir:"*) ;;
    *) say "$dir is not on PATH: add it with  export PATH=\"$dir:\$PATH\"" ;;
esac

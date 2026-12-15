#!/bin/sh
# Registry-free Debian/Linux build. Requires rustc on PATH, the platform
# linker and libzstd-dev. No cargo invocation or dependency resolution.
# Usage: sh tools/build-offline.sh [--test]
set -eu
cd "$(dirname "$0")/.."
out=${GDELTA_OFFLINE_OUT:-target/offline}
case "$*" in
    ""|--test) ;;
    *) echo 'usage: sh tools/build-offline.sh [--test]' >&2; exit 2 ;;
esac
mkdir -p "$out"
CARGO_PKG_VERSION=$(sed -n 's/^version = "\([^"]*\)".*/\1/p' crates/gguf-delta/Cargo.toml)
: "${CARGO_PKG_VERSION:?missing CLI package version}"
export CARGO_PKG_VERSION

compile() {
    rustc --edition=2021 -D warnings -O --cfg 'feature="system-zstd"' "$@"
}

core=crates/gdelta-core
rlib="$out/libgdelta_core.rlib"
# Mirror build.rs explicitly: direct rustc never executes build scripts.
compile --crate-type=rlib --crate-name gdelta_core "$core/src/lib.rs" -l zstd -o "$rlib"
compile --crate-name gguf_delta crates/gguf-delta/src/main.rs \
    --extern "gdelta_core=$rlib" -o "$out/gguf-delta"
"$out/gguf-delta" --version

if [ "${1:-}" = --test ]; then
    compile --test --crate-name gdelta_core "$core/src/lib.rs" -l zstd -o "$out/unit"
    compile --test "$core/tests/conformance.rs" --extern "gdelta_core=$rlib" -o "$out/conformance"
    "$out/unit"
    "$out/conformance"
fi

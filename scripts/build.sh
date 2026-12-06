#!/bin/sh
# Builds dist/portable_simd.wasm (wasm32 + simd128) from crates/wasm.
set -eu
cd "$(dirname "$0")/.."
RUSTFLAGS="-C target-feature=+simd128" cargo build --release -p portable-simd-wasm --target wasm32-unknown-unknown
mkdir -p dist
cp target/wasm32-unknown-unknown/release/portable_simd.wasm dist/portable_simd.wasm
ls -l dist/portable_simd.wasm

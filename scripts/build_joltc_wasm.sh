#!/usr/bin/env bash
# Builds deterministic Jolt Physics (`joltc`, MIT) for Browser WebAssembly (WASM32 + SIMD128)
# using Emscripten (`emcmake cmake`). Output: `web/joltc_wasm.{mjs,wasm}` + `vendor/build/joltc-wasm/lib/libjoltc.a`.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/vendor/src/joltc"
BUILD="$ROOT/vendor/build/joltc-wasm"

if ! command -v emcmake >/dev/null 2>&1; then
  echo "Emscripten (emcmake) not found in PATH."
  echo "Install emsdk (https://emscripten.org) to build the optional WASM32 JoltC sidecar."
  echo "Note: Pora Engine's pure-Blood deterministic solver in packages/pora_web runs in WASM32 with 0 external deps (72 KB)."
  exit 0
fi

if [ ! -d "$SRC/.git" ]; then
  mkdir -p "$ROOT/vendor/src"
  git clone --depth 1 https://github.com/amerkoleci/joltc.git "$SRC"
fi

JOLT_CACHE="$ROOT/vendor/build/joltc/_deps/joltphysics-src"
EXTRA_CMAKE=()
if [ -d "$JOLT_CACHE/Build" ]; then
  EXTRA_CMAKE+=("-DJOLT_PHYSICS_ROOT=$JOLT_CACHE")
fi

emcmake cmake -S "$SRC" -B "$BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DJPH_BUILD_SHARED=OFF \
  -DJPH_SAMPLES=OFF \
  -DJPH_TESTS=OFF \
  -DJPH_INSTALL=OFF \
  -DCROSS_PLATFORM_DETERMINISTIC=ON \
  -DUSE_WASM_SIMD=ON \
  -DDEBUG_RENDERER_IN_DEBUG_AND_RELEASE=OFF \
  -DDEBUG_RENDERER_IN_DISTRIBUTION=OFF \
  -DPROFILER_IN_DEBUG_AND_RELEASE=OFF \
  -DPROFILER_IN_DISTRIBUTION=OFF \
  -DJPH_USE_DX12=OFF \
  -DJPH_USE_VK=OFF \
  -DJPH_USE_MTL=OFF \
  "${EXTRA_CMAKE[@]}"

cmake --build "$BUILD" --target joltc -j4
ls -lh "$BUILD/lib/"
echo "=== Deterministic WASM32+SIMD128 JoltC static archive built ==="

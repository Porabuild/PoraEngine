#!/usr/bin/env bash
# Builds static cross-platform deterministic Jolt Physics (`libjoltc.a` + `libJolt.a`, MIT)
# and copies the static archives + C header physically into `packages/pora_physics_jolt/vendor/`.
# (Blood packages prohibit symlinks and paths outside the package directory.)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/vendor/src/joltc"
BUILD="$ROOT/vendor/build/joltc-static"
PKG_VENDOR="$ROOT/packages/pora_physics_jolt/vendor"

if [ ! -d "$SRC/.git" ]; then
  mkdir -p "$ROOT/vendor/src"
  git clone --depth 1 https://github.com/amerkoleci/joltc.git "$SRC"
fi

# Reuse already-fetched JoltPhysics source if present to avoid re-downloading
JOLT_CACHE="$ROOT/vendor/build/joltc/_deps/joltphysics-src"
EXTRA_CMAKE=()
if [ -d "$JOLT_CACHE/Build" ]; then
  EXTRA_CMAKE+=("-DJOLT_PHYSICS_ROOT=$JOLT_CACHE")
fi

ARCH="$(uname -m)"
if [ "$(uname -s)" = "Darwin" ]; then
  EXTRA_CMAKE+=("-DCMAKE_OSX_ARCHITECTURES=$ARCH" "-DCMAKE_OSX_DEPLOYMENT_TARGET=15.0")
fi

cmake -S "$SRC" -B "$BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF \
  -DINTERPROCEDURAL_OPTIMIZATION=OFF \
  -DUSE_STATIC_MSVC_RUNTIME_LIBRARY=OFF \
  -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL \
  -DCMAKE_CXX_VISIBILITY_PRESET=default \
  -DCMAKE_C_VISIBILITY_PRESET=default \
  -DJPH_BUILD_SHARED=OFF \
  -DJPH_SAMPLES=OFF \
  -DJPH_TESTS=OFF \
  -DJPH_INSTALL=OFF \
  -DCROSS_PLATFORM_DETERMINISTIC=ON \
  -DDEBUG_RENDERER_IN_DEBUG_AND_RELEASE=OFF \
  -DDEBUG_RENDERER_IN_DISTRIBUTION=OFF \
  -DPROFILER_IN_DEBUG_AND_RELEASE=OFF \
  -DPROFILER_IN_DISTRIBUTION=OFF \
  -DJPH_USE_DX12=OFF \
  -DJPH_USE_VK=OFF \
  -DJPH_USE_MTL=OFF \
  "${EXTRA_CMAKE[@]}"

cmake --build "$BUILD" --config Release --target joltc -j4

mkdir -p "$PKG_VENDOR/include" "$PKG_VENDOR/lib"
cp "$SRC/include/joltc.h" "$PKG_VENDOR/include/joltc.h"
if [ -f "$BUILD/lib/Release/joltc.lib" ]; then
  cp "$BUILD/lib/Release/joltc.lib" "$PKG_VENDOR/lib/joltc.lib"
  cp "$BUILD/lib/Release/Jolt.lib" "$PKG_VENDOR/lib/Jolt.lib"
elif [ -f "$BUILD/lib/joltc.lib" ]; then
  cp "$BUILD/lib/joltc.lib" "$PKG_VENDOR/lib/joltc.lib"
  cp "$BUILD/lib/Jolt.lib" "$PKG_VENDOR/lib/Jolt.lib"
else
  cp "$BUILD/lib/libjoltc.a" "$PKG_VENDOR/lib/libjoltc.a"
  cp "$BUILD/lib/libJolt.a" "$PKG_VENDOR/lib/libJolt.a"
fi

ls -lh "$PKG_VENDOR/include/joltc.h" "$PKG_VENDOR/lib/"
echo "=== Static JoltC (MIT, CROSS_PLATFORM_DETERMINISTIC=ON) ready ==="

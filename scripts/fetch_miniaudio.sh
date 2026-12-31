#!/usr/bin/env bash
# Fetches the single-header `miniaudio.h` (MIT-0) into `packages/pora_audio/vendor/include/`, pinned by version and hash.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DST="$ROOT/packages/pora_audio/vendor/include/miniaudio.h"
VERSION="0.11.26"
SHA256="6b376c7fbb1352ba1e0e432ab66069b335ea9405e45cb6c30b97ef0f3c9c3e0e"

sha256_of() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

if [ ! -f "$DST" ]; then
  mkdir -p "$(dirname "$DST")"
  echo "Downloading miniaudio $VERSION..."
  curl -fsSL --retry 5 --retry-delay 2 --retry-all-errors \
    "https://raw.githubusercontent.com/mackron/miniaudio/$VERSION/miniaudio.h" -o "$DST.part"
  if [ "$(sha256_of "$DST.part")" != "$SHA256" ]; then
    rm -f "$DST.part"
    echo "miniaudio $VERSION does not have the expected hash" >&2
    exit 1
  fi
  mv "$DST.part" "$DST"
fi
if [ "$(sha256_of "$DST")" != "$SHA256" ]; then
  echo "$DST is not miniaudio $VERSION; delete it and run this again" >&2
  exit 1
fi

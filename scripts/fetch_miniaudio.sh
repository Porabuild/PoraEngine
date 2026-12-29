#!/usr/bin/env bash
# Fetches official MIT-0 single-header `miniaudio.h` into `packages/pora_audio/vendor/include/`.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DST="$ROOT/packages/pora_audio/vendor/include/miniaudio.h"
mkdir -p "$(dirname "$DST")"

if [ ! -f "$DST" ]; then
  echo "Downloading miniaudio.h (MIT-0)..."
  curl -fsSL --retry 5 --retry-delay 2 --retry-all-errors \
    "https://raw.githubusercontent.com/mackron/miniaudio/master/miniaudio.h" -o "$DST"
fi
ls -lh "$DST"

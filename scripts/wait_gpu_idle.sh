#!/usr/bin/env bash
# Waits until no other program is using the GPU (macOS), so the timing taken next measures only our frame.
# Usage: wait_gpu_idle.sh [max seconds]. Exits 1 if the GPU never stays idle: the frame was not measured.
set -euo pipefail
LIMIT="${1:-900}"
IDLE_PCT=10
NEED=5
quiet=0
busy=""
for ((waited = 0; waited < LIMIT; waited++)); do
  busy="$(ioreg -r -d 1 -c IOAccelerator | sed -nE 's/.*"Device Utilization %"=([0-9]+).*/\1/p' | head -1)"
  if [ -z "$busy" ]; then echo "GPU_NOT_MEASURED: cannot read GPU use" >&2; exit 1; fi
  if [ "$busy" -lt "$IDLE_PCT" ]; then quiet=$((quiet + 1)); else quiet=0; fi
  if [ "$quiet" -ge "$NEED" ]; then echo "GPU_IDLE: after ${waited}s"; exit 0; fi
  sleep 1
done
echo "GPU_NOT_MEASURED: another program kept the GPU busy for ${LIMIT}s (now ${busy}%). Close it and run again." >&2
exit 1

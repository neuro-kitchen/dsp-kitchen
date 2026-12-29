#!/usr/bin/env bash
set -euo pipefail
# Standalone smoke test: collects 5 s to raw.bin, converts to compressed raw.zarr, deletes raw.bin
IMAGE="${1:-localhost/dspk-device:dev}"
DATA_DIR="${2:-/tmp/dspk-template-smoke}"
mkdir -p "$DATA_DIR"
podman run --rm --read-only --tmpfs /tmp --userns=keep-id \
  -v "$DATA_DIR:/data:Z" "$IMAGE" \
  --generator --channels 2 --rate 400 --format i32 --self-test 5 --overwrite

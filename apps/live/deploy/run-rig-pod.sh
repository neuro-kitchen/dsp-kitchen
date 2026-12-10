#!/usr/bin/env bash
# Launches the 3-container Podman pod (`dspk-rig`) for the Video + Ephys streaming experiment:
#   1. dspk-ephys       (127.0.0.1:50060) — 385 ch @ 30 kHz replay, autonomous raw.bin -> raw.zarr
#   2. dspk-video       (127.0.0.1:50061) — media.0-45s.mp4 (119 fps H.264 Annex-B)
#   3. dspk-coordinator (127.0.0.1:50050) — control plane + Turso session.db (no tap data)
set -euo pipefail

IMAGE="${DSPK_DEVICE_IMAGE:-localhost/dspk-device:dev}"
VIDEOS_DIR="${DSPK_VIDEOS_DIR:-/home/yezuss1/dev/rustProjects/neuro-kitchen/datasets/videos}"
DATA_DIR="${DSPK_RIG_DATA:-/tmp/dspk-rig-data}"
DEPLOY_DIR="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$DATA_DIR/ephys" "$DATA_DIR/video" "$DATA_DIR/coordinator"

# Clean up any prior pod cleanly
podman pod rm -f dspk-rig >/dev/null 2>&1 || true

podman pod create --name dspk-rig --network host

podman run -d --pod dspk-rig --name dspk-ephys \
  -v "$VIDEOS_DIR:/data/videos:ro,z" \
  -v "$DATA_DIR/ephys:/data/ephys:Z" \
  -v "$DEPLOY_DIR/device.ephys.toml:/etc/dspk/device.toml:ro,z" \
  "$IMAGE" --config /etc/dspk/device.toml --pair

podman run -d --pod dspk-rig --name dspk-video \
  -v "$VIDEOS_DIR:/data/videos:ro,z" \
  -v "$DATA_DIR/video:/data/video:Z" \
  -v "$DEPLOY_DIR/device.video.toml:/etc/dspk/device.toml:ro,z" \
  "$IMAGE" --config /etc/dspk/device.toml --pair

podman run -d --pod dspk-rig --name dspk-coordinator \
  -v "$DATA_DIR/coordinator:/data/coordinator:Z" \
  -v "$DEPLOY_DIR/coordinator.toml:/etc/dspk/coordinator.toml:ro,z" \
  --entrypoint /usr/local/bin/dspk-coordinator \
  "$IMAGE" --config /etc/dspk/coordinator.toml

echo "Pod 'dspk-rig' started:"
podman ps --pod --filter pod=dspk-rig

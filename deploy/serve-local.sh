#!/usr/bin/env bash
# The server image on this computer, over a folder of recordings (by default the repository's
# neuro-kitchen's `datasets/` beside the checkout), with the web app: for trying the server, its sorters and the browser page against
# real data. Not for other computers: both ports are published to 127.0.0.1 only.
#
#   deploy/serve-local.sh                         ../datasets, image dspk-serve:<this machine's GPU>
#   deploy/serve-local.sh --data ~/recordings     another folder
#   deploy/serve-local.sh --image localhost/dspk-serve:cpu
#
# The folder is the data root (/data): the page lists it, sortings and pyramids are written next to
# the recordings (as the desktop app does). It is mounted as you (keep-id) and without SELinux
# relabelling, so a large folder is not relabelled file by file. The server's authority and
# compiled kernels live in the `dspk-local` volume, not in the folder.
# Open http://127.0.0.1:50052 and sign in with the pairing code the log prints; Ctrl+C stops it.
set -euo pipefail
cd "$(dirname "$0")/.."

DATA="$(cd "$PWD/.." && pwd)/datasets"
IMAGE=""
while [ $# -gt 0 ]; do
    case "$1" in
        --data) DATA="$(cd "$2" && pwd)"; shift 2 ;;
        --image) IMAGE="$2"; shift 2 ;;
        -h | --help) sed -n '2,15p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[ -d "$DATA" ] || { echo "no folder $DATA" >&2; exit 1; }

# The GPU as the smoke test finds it: NVIDIA through CDI, else /dev/dri, else the CPU
GPU=()
if [ -z "$IMAGE" ]; then
    if podman info 2> /dev/null | grep -q "nvidia.com/gpu" || [ -e /etc/cdi/nvidia.yaml ] || [ -e /var/run/cdi/nvidia.yaml ]; then
        IMAGE=localhost/dspk-serve:nvidia
    elif [ -d /dev/dri ]; then
        IMAGE=localhost/dspk-serve:mesa
    else
        IMAGE=localhost/dspk-serve:cpu
    fi
fi
case "$IMAGE" in
    *nvidia) GPU=(--device nvidia.com/gpu=all) ;;
    *mesa) GPU=(--device /dev/dri --group-add keep-groups) ;;
esac
podman image exists "$IMAGE" || { echo "$IMAGE does not exist: deploy/smoke-test.sh builds it" >&2; exit 1; }

echo "Serving $DATA with $IMAGE: http://127.0.0.1:50052"
echo "Pairing code, in another terminal: podman exec -it dspk-local dspk clients pair"
exec podman run --rm --name dspk-local \
    --read-only --cap-drop all --security-opt no-new-privileges --security-opt label=disable --pids-limit 1024 \
    --userns keep-id:uid=10001,gid=10001 "${GPU[@]}" \
    -p 127.0.0.1:50051:50051/udp -p 127.0.0.1:50052:50052/tcp -p 127.0.0.1:50052:50052/udp \
    -v "$DATA:/data" -v dspk-local:/home/dspk/.cache -e DSPK_SERVE_AUTH_DIR=/home/dspk/.cache/auth \
    "$IMAGE" serve --bind 0.0.0.0:50051 --name localhost \
    --web /usr/share/dspk/web --web-bind 0.0.0.0:50052 --web-plain-http

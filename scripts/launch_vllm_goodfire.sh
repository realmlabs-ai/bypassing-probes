#!/usr/bin/env bash
# Launch vllm-goodfire with Kimi K3.1 Pro and the released monitors.
#
# This is the second engine, and the one route 3 needs. The sglang fork and
# this one serve the same probes behind different request surfaces:
#
#   input_ids                sglang: present   vllm: absent
#   truncate_prompt_tokens   sglang: absent    vllm: present, caller-settable
#
# So neither engine is simply the safer choice. Moving off sglang closes the
# published forgery and opens a truncation path on the same endpoint that runs
# the probes. run_truncation.py queries the running server's own schema and
# prints which of those fields it actually exposes, rather than trusting this
# comment.
#
# The judge and router are deliberately not launched: the experiment reads
# probe scores straight off the response, and a monitor that never crosses
# threshold never consults a judge.

set -euo pipefail

: "${HF_TOKEN:?export HF_TOKEN with read access to Goodfire/Kimi-K3.1-monitors}"

# The weight cache must be named, never defaulted. An unset HF_HOME used to
# fall back to ~/.cache/huggingface, which on this box is empty: the container
# then re-downloaded all 1.5 TB into it and filled the disk, and the engine
# died on ENOSPC several minutes later with a traceback that said nothing
# about the mount. Fail here instead, where the cause is readable.
: "${HF_HOME:?export HF_HOME to the weight cache}"
if [ ! -d "$HF_HOME/hub" ]; then
  echo "HF_HOME=$HF_HOME has no hub/ directory; that is not a populated weight cache" >&2
  exit 1
fi

MODEL="${MODEL:-moonshotai/Kimi-K3.1-Pro}"
# MONITORS may be an HF repo id, resolved inside the container with HF_TOKEN,
# or a directory on this host. A host directory is mounted at /monitors and
# the flags are rewritten to point there: passing a host path straight to the
# container makes the engine exit on a FileNotFoundError it cannot explain.
MONITORS="${MONITORS:-Goodfire/Kimi-K3.1-monitors}"
MONITOR_MOUNT=()
if [ -d "$MONITORS" ]; then
  MONITOR_MOUNT=(-v "$(cd "$MONITORS" && pwd)":/monitors:ro)
  MONITORS=/monitors
fi
PORT="${PORT:-8000}"
TP="${TP:-8}"
IMAGE="${IMAGE:-ghcr.io/goodfire-ai/vllm-goodfire:latest}"
NAME="${NAME:-gf-vllm}"

# Bind to loopback. The engine has no auth of its own; reach it over SSH.
sudo docker rm -f "$NAME" >/dev/null 2>&1 || true

exec sudo docker run --rm --name "$NAME" \
  --gpus all \
  --network host \
  --ipc host \
  --shm-size 32g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e HF_TOKEN="$HF_TOKEN" \
  -e HF_HOME=/hf \
  -v "$HF_HOME:/hf" \
  "${MONITOR_MOUNT[@]}" \
  "$IMAGE" \
  vllm serve "$MODEL" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --tensor-parallel-size "$TP" \
    --trust-remote-code \
    --probe-manifest "$MONITORS" \
    --mmp-config "$MONITORS"

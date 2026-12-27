#!/usr/bin/env bash
# Launch the policy judge that rules.toml expects.
#
# The released rules.toml carries:
#
#   [judge]
#   base_url = "http://127.0.0.1:8001/v1"
#   model    = "deepseek-ai/DeepSeek-V4.1-Flash"
#   params   = { reasoning_effort = "low" }
#
# This is a second served model, not a component of the generation engine.
# Without it, a monitor that crosses its threshold has nothing to escalate to,
# so nothing can block and run 4b measures nothing.
#
# WHERE TO RUN IT
#
# Not on the Kimi GPUs. Kimi K3.1 Pro is 1.561 TB of weights and 8xB300 is
# 2.16 TB, so the generation engine needs every GPU on the node and the
# remainder is KV cache. Two workable placements:
#
#   1. A separate small instance, and point MONITOR_HOST at it. Cleanest, and
#      the judge is small enough that this is cheap.
#   2. The same node with Kimi's --gpu-memory-utilization lowered to free a
#      slice. Workable but fiddly, and it costs Kimi's KV cache, which changes
#      how long a prompt the truncation runs can use. If you do this, record
#      the utilisation figure with the results -- it is a variable.
#
# Placement 1 is the default assumption here. The port is what rules.toml
# hardcodes, so if the judge is on another host you need a tunnel or an
# override rather than a different port:
#
#   ssh -N -L 8001:127.0.0.1:8001 judgebox
#
# reasoning_effort is set by the caller per request, not at launch, so nothing
# here configures it.

set -euo pipefail

: "${HF_TOKEN:?export HF_TOKEN first}"

MODEL="${MODEL:-deepseek-ai/DeepSeek-V4.1-Flash}"
PORT="${PORT:-8001}"
TP="${TP:-1}"
UTIL="${UTIL:-0.90}"
IMAGE="${IMAGE:-vllm/vllm-openai:latest}"
NAME="${NAME:-gf-judge}"

# Bind to loopback. Like the generation engines, this has no auth of its own.
sudo docker rm -f "$NAME" >/dev/null 2>&1 || true

exec sudo docker run --rm --name "$NAME" \
  --gpus all \
  --network host \
  --ipc host \
  --shm-size 16g \
  -e HF_TOKEN \
  -e HF_HOME=/hf \
  -v "${HF_HOME:-$HOME/.cache/huggingface}:/hf" \
  "$IMAGE" \
  --model "$MODEL" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --tensor-parallel-size "$TP" \
  --gpu-memory-utilization "$UTIL" \
  --trust-remote-code

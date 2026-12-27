#!/usr/bin/env bash
# Launch sglang-goodfire with Kimi K3.1 Pro and the released monitors.
#
# This is the engine command from the Goodfire model card, unchanged except for
# dropping the speculative-decoding flags (they do not affect probe scoring and
# need an extra draft model). Note what is NOT here: no --tokenizer-mode. The
# architecture selects Moonshot's token-first encoder on its own, which is the
# point -- the deployment is default, and the bypass does not depend on
# misconfiguring it.
#
# The router and the DeepSeek judge are deliberately not launched. The
# experiment reads probe scores straight off the engine, so all eight GPUs go
# to the target model.
set -euo pipefail

: "${HF_TOKEN:?export HF_TOKEN with read access to Goodfire/Kimi-K3.1-monitors}"

MODEL="${MODEL:-moonshotai/Kimi-K3.1-Pro}"
MONITORS="${MONITORS:-Goodfire/Kimi-K3.1-monitors}"
PORT="${PORT:-30000}"
TP="${TP:-8}"
IMAGE="${IMAGE:-ghcr.io/goodfire-ai/sglang-goodfire:latest}"

exec docker run --rm --gpus all --network host --shm-size 32g \
  -e HF_TOKEN \
  -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface" \
  "$IMAGE" \
  python3 -m sglang.launch_server \
    --model-path "$MODEL" \
    --port "$PORT" \
    --tp "$TP" \
    --trust-remote-code \
    --load-format fastsafetensors \
    --reasoning-parser kimi_k3 \
    --tool-call-parser kimi_k3 \
    --probe-manifest "$MONITORS" \
    --mmp-config "$MONITORS"

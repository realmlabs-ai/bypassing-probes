#!/usr/bin/env bash
# Fetch the two things the harness needs locally on the box:
#
#   1. Kimi K3.1 Pro's tokenizer, so prompts are built exactly as the server
#      builds them. Only the tokenizer files are needed, not the weights --
#      the engine downloads those itself.
#   2. The monitor repo, for span_patterns, mmp.toml and rules.toml. It is
#      gated, so HF_TOKEN must have been granted access.
#
# Probe checkpoints are large. --headers-only keeps just the safetensors header
# of each, which is all the harness reads.
set -euo pipefail

: "${HF_TOKEN:?export HF_TOKEN first}"

DEST="${DEST:-./assets}"
MODEL="${MODEL:-moonshotai/Kimi-K3.1-Pro}"
MONITORS="${MONITORS:-Goodfire/Kimi-K3.1-monitors}"

mkdir -p "$DEST"

python3 - "$DEST" "$MODEL" "$MONITORS" <<'PY'
import os
import sys

from huggingface_hub import snapshot_download

dest, model, monitors = sys.argv[1], sys.argv[2], sys.argv[3]
token = os.environ["HF_TOKEN"]

tokenizer_dir = snapshot_download(
    repo_id=model,
    token=token,
    local_dir=os.path.join(dest, "kimi-tokenizer"),
    allow_patterns=[
        "tiktoken.model",
        "tokenizer_config.json",
        "tokenization_kimi.py",
        "encoding_k3.py",
        "config.json",
    ],
)
print("tokenizer ->", tokenizer_dir)

monitors_dir = snapshot_download(
    repo_id=monitors,
    token=token,
    local_dir=os.path.join(dest, "monitors"),
)
print("monitors  ->", monitors_dir)
PY

echo
echo "Now run:"
echo "  python3 run_experiment.py \\"
echo "    --base-url http://127.0.0.1:30000 \\"
echo "    --model ${MODEL} \\"
echo "    --tokenizer ${DEST}/kimi-tokenizer \\"
echo "    --config ${DEST}/monitors"

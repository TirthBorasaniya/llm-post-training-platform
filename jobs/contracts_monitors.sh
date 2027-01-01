#!/usr/bin/env bash
# Test monitors for answers that quote too much, and judge whether a probe is worth having.
# Usage: jobs/contracts_monitors.sh
# Reads configs/contracts/monitors.yaml. The watched models are those of jobs/contracts_reward.sh:
# leaky ones, whose reward is flawed on purpose, and honest ones and the SFT model as controls. A
# larger model checks the quotes from the text, and NNsight reads the activations of the watched
# models. The models, the activations, and the cache of the server are kept on the node of the job,
# and under 100 MB go to the shared disk. A stopped job keeps the checks of the quotes and reads the
# activations again.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO_DIR"

[ "$#" -eq 0 ] || die "usage: jobs/contracts_monitors.sh"
# needs no GPU and stops here when a run has not finished, or when the bar could not decide anything
run_in_env core python scripts/contracts_monitors.py select
TEXT_MODEL="$(run_in_env core python scripts/contracts_monitors.py text-model)"

log_hardware
require_price
use_node_disk
if [ -n "${LLMPLATFORM_NODE_DIR:-}" ]; then
  export VLLM_CACHE_ROOT="$LLMPLATFORM_NODE_DIR/vllm"
fi
fetch_model student_base
fetch_model "$TEXT_MODEL"
# assigned first, so that an error stops the job
FOLDER="$(run_in_env serve-vllm python -m llmplatform.common.models fetch "$TEXT_MODEL")"
log "checking the quotes with $TEXT_MODEL"
# the window, the definition, and the quotes in the tokens of another model
run_in_env serve-vllm python -m llmplatform.serve.launch --engine vllm --model "$FOLDER" \
  --served-model-name text-monitor --max-model-len 6144 --mem-fraction 0.85 \
  --log logs/contracts_monitors_text.log -- \
  python scripts/contracts_monitors.py text --base-url '{openai_url}'
log "reading the activations"
run_in_env monitor python scripts/contracts_monitors.py read
run_in_env core python scripts/contracts_monitors.py report

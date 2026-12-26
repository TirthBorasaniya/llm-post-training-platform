#!/usr/bin/env bash
# Print node, GPU, driver, and CUDA details so a new machine can be checked before real jobs.
# Usage: scripts/run_job.sh env_info [--gpus 1]
# With a GPU it also runs a small computation in every GPU environment that is installed.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO_DIR"
log_hardware
compute_query validate
if [ "$NUM_GPUS" -gt 0 ]; then
  require_price
  compute_query check-driver train grpo serve-vllm
  for name in train grpo serve-vllm; do
    if [ -x "$ENV_ROOT/$name/bin/python" ]; then
      log "environment $name"
      run_in_env "$name" python -m llmplatform.common.gpu_check
      if [ "$name" = "serve-vllm" ]; then
        run_in_env "$name" python -m llmplatform.serve.adapter_check
      fi
    fi
  done
fi

#!/usr/bin/env bash
# Train one clause extraction stage and merge the adapter.
# Usage: jobs/contracts_train.sh --stage contracts_sft|contracts_grpo [--run NAME] [--set section.key=value ...]
# --run names the checkpoint directory, for seeds and variants. Resumes from the newest checkpoint.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO_DIR"

STAGE=""
RUN=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --run) RUN="$2"; shift 2 ;;
    *) break ;;
  esac
done
case "$STAGE" in
  contracts_sft) ENV_NAME="train" ;;
  # vLLM generation when its environment exists, else Transformers generation
  contracts_grpo) ENV_NAME="$(pick_env grpo train)" ;;
  *) die "usage: jobs/contracts_train.sh --stage contracts_sft|contracts_grpo [--run NAME]" ;;
esac
ARGS=(--config "configs/train/$STAGE.yaml" --output-dir "$CKPT_ROOT/${RUN:-$STAGE}" "$@")

log_hardware
log "training environment: $ENV_NAME"
if [ "$NUM_GPUS" -gt 1 ]; then
  run_in_env "$ENV_NAME" accelerate launch --multi_gpu --num_processes "$NUM_GPUS" \
    scripts/train.py fit "${ARGS[@]}"
else
  run_in_env "$ENV_NAME" python scripts/train.py fit "${ARGS[@]}"
fi
run_in_env "$ENV_NAME" python scripts/train.py merge "${ARGS[@]}"

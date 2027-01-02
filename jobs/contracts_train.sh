#!/usr/bin/env bash
# Train one clause extraction stage and merge the adapter.
# Usage: jobs/contracts_train.sh --stage contracts_sft|contracts_grpo [--run NAME] [--fresh] [--adapter-only]
#                                [--model-copy DIR] [--set section.key=value ...]
# --run names the checkpoint directory, for seeds and variants. Resumes from the newest checkpoint;
# --fresh starts an unfinished run over, for speeds that have to come from one process.
# --adapter-only merges nothing. --model-copy names a copy of the starting model to read instead.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO_DIR"

STAGE=""
RUN=""
MERGE=1
FIT=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --run) RUN="$2"; shift 2 ;;
    --fresh) FIT+=(--no-resume); shift ;;
    --adapter-only) MERGE=0; shift ;;
    *) break ;;
  esac
done
case "$STAGE" in
  contracts_sft) ENV_NAME="train" ;;
  # vLLM generation when its environment exists, else Transformers generation
  contracts_grpo | contracts_grpo_real | contracts_grpo_leaky | contracts_grpo_penalized)
    ENV_NAME="$(pick_env grpo train)"
    ;;
  *)
    die "usage: jobs/contracts_train.sh --stage STAGE [--run NAME], where STAGE is contracts_sft," \
      "contracts_grpo, contracts_grpo_real, contracts_grpo_leaky, or contracts_grpo_penalized"
    ;;
esac
ARGS=(--config "configs/train/$STAGE.yaml" --output-dir "$CKPT_ROOT/${RUN:-$STAGE}" "$@")

log_hardware
log "training environment: $ENV_NAME"
if [ "$STAGE" != contracts_sft ]; then
  # the configured micro-batch works on every GPU, only slower, so training goes on without a trial
  run_in_env "$ENV_NAME" python scripts/train.py micro-batch "${ARGS[@]}" ||
    log "the micro-batch trial failed; training with the configured micro-batch"
fi
if [ "$NUM_GPUS" -gt 1 ]; then
  run_in_env "$ENV_NAME" accelerate launch --multi_gpu --num_processes "$NUM_GPUS" \
    scripts/train.py fit "${ARGS[@]}" ${FIT[@]+"${FIT[@]}"}
else
  run_in_env "$ENV_NAME" python scripts/train.py fit "${ARGS[@]}" ${FIT[@]+"${FIT[@]}"}
fi
if [ "$MERGE" -eq 1 ]; then
  run_in_env "$ENV_NAME" python scripts/train.py merge "${ARGS[@]}" \
    --merged-dir "$MERGED_ROOT/${RUN:-$STAGE}/merged"
fi

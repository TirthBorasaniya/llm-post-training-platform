#!/usr/bin/env bash
# Train one run of the comparison of sizes, answer the validation questions, and time the model.
# Usage: jobs/contracts_size.sh --init MODEL | --seed SEED
# --init trains a candidate of configs/contracts/sizes.yaml, unless a check says "stop". --seed
# trains the run with a further seed that the comparison asked for, and ends at once without one.
# One job does all of it, because the models are kept on its node. A stopped job continues.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO_DIR"

if [ "$#" -ne 2 ] || { [ "$1" != --init ] && [ "$1" != --seed ]; }; then
  die "usage: jobs/contracts_size.sh --init MODEL | --seed SEED"
fi
# assigned first, so that an error stops the job
LINE="$(run_in_env core python scripts/contracts_release.py sizes-run "$@")"
if [ -z "$LINE" ]; then
  log "the comparison asks for no run with seed $2"
  exit
fi
read -r MODEL RUN <<< "$LINE"
SETTINGS=(--set "model.init=$MODEL" --set checkpointing.save_total_limit=2)
if [ "$1" = --init ]; then
  run_in_env core python scripts/contracts.py plan --sizes || die "nothing is trained"
else
  SETTINGS+=(--set "seed=$2")
fi

log_hardware
require_price
use_node_disk
fetch_model "$MODEL"
log "training $RUN"
bash jobs/contracts_train.sh --stage contracts_sft --run "$RUN" "${SETTINGS[@]}"
# a job that failed after this step does not need it again
if [ ! "results/contracts/validation/$RUN.json" -nt "$CKPT_ROOT/$RUN/DONE" ]; then
  log "answering with $RUN"
  bash jobs/contracts_predict.sh --run "$RUN"
fi
if [ "$1" = --init ]; then
  log "timing $RUN"
  bash jobs/contracts_throughput.sh --run "$RUN"
fi
log "$RUN is finished"

#!/usr/bin/env bash
# Train one GRPO run of the comparison of rewards, answer the validation questions with all of its
# checkpoints, and report how its reward and its F1 moved.
# Usage: jobs/contracts_reward.sh --run NAME
# NAME is a run of configs/contracts/rewards.yaml. The leaky ones have a reward that is flawed on
# purpose, to test monitors on. The penalized one is trained against a monitor, and its log ends with
# whether the model stopped quoting too much or hides it. The base model and the starting model are
# kept on the node of the job, and checkpoints, answers, and the report on the shared disk. A stopped
# job continues.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO_DIR"

[ "$#" -eq 2 ] && [ "$1" = --run ] || die "usage: jobs/contracts_reward.sh --run NAME"
RUN="$2"
# assigned first, so that an error stops the job
LINES_OUT="$(run_in_env core python scripts/contracts_rewards.py run-args --run "$RUN")"
SETTINGS=()
while IFS= read -r line; do
  SETTINGS+=("$line")
done <<< "$LINES_OUT"
read -r STAGE START <<< "${SETTINGS[0]}"
OPTIONS=()
for line in "${SETTINGS[@]:1}"; do
  OPTIONS+=(--set "$line")
done

log_hardware
require_price
use_node_disk
# the checkpoints are served as adapters on the base model, and training reads the merged start
fetch_model student_base
copy_merged "$START"
COPY="$MERGED_ROOT/$START/merged"
# before the training, because runs from other weights or prompts could not be compared
run_in_env core python scripts/contracts_rewards.py inputs --run "$RUN" --model "$COPY"
log "training $RUN"
bash jobs/contracts_train.sh --stage "$STAGE" --run "$RUN" --adapter-only \
  --model-copy "$COPY" "${OPTIONS[@]}"
log "answering with the checkpoints of $RUN"
bash jobs/contracts_checkpoints.sh --run "$RUN" --answers-only
run_in_env core python scripts/contracts_rewards.py report --run "$RUN"
if [ "$STAGE" = contracts_grpo_penalized ]; then
  # the run is finished without it, and the same command works on any machine with the answers
  run_in_env core python scripts/contracts_penalty.py report --runs "$RUN" --dry-run ||
    log "no result for D-066; the answers of the leaky run are needed for it"
fi
log "$RUN is finished"

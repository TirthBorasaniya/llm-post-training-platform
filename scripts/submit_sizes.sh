#!/usr/bin/env bash
# Submit the jobs that compare base models of several sizes, each after the jobs that it needs.
# Usage: scripts/submit_sizes.sh check|full [GPU_TYPE]
# check downloads the candidates of configs/contracts/sizes.yaml and runs every path for a few steps.
# full reads the results of these checks first and submits nothing when they say "stop". It trains,
# answers, and times every candidate, and then compares all models. Speeds can be compared on one
# GPU type only, which is h200 unless another one is named. Needs SLURM.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
# shellcheck source=jobs/lib.sh
. "$REPO_DIR/jobs/lib.sh"

PART="${1:-}"
GPU=(--gpu-type "${2:-h200}")
case "$PART" in
  check | full) ;;
  *) die "usage: scripts/submit_sizes.sh check|full [GPU_TYPE]" ;;
esac
[ "$(compute_query backend)" = slurm ] ||
  die "without SLURM, run the jobs in section 7 of docs/runbook.md one after the other"

platform_python() {
  PYTHONPATH="$REPO_DIR/src" "$(bootstrap_python)" "$@"
}

# submit a job, show its number, and print it alone; of a chain, that of the last job
submit() {
  local lines
  lines="$(scripts/run_job.sh "$@")" || return 1
  echo "$lines" >&2
  echo "${lines##* }"
}

# print how many chained jobs a full run needs, the last column of the plan
jobs_needed() {
  platform_python scripts/contracts.py plan --init "$1" |
    awk '$1 == "contracts_sft" {print $NF}'
}

SETTINGS="$(platform_python -c '
from llmplatform.contracts.sizes import load_sizes_config
settings = load_sizes_config()
for item in (settings.reference, *settings.candidates):
    print(item.model, item.run)')"
MODELS=()
RUNS=()
while read -r model run; do
  MODELS+=("$model")
  RUNS+=("$run")
done <<< "$SETTINGS"
# the reference comes first and is trained already
REFERENCE="${RUNS[0]}"
CANDIDATES=("${MODELS[@]:1}")

if [ "$PART" = check ]; then
  fetched="$(submit fetch_models -- "${CANDIDATES[@]}")"
  for model in "${CANDIDATES[@]}"; do
    submit contracts_check "${GPU[@]}" --dependency "$fetched" -- --init "$model" > /dev/null
  done
  exit
fi

CHECKED=()
for model in "${CANDIDATES[@]}"; do
  CHECKED+=(--init "$model")
done
platform_python scripts/contracts.py plan "${CHECKED[@]}" || die "nothing was submitted"

TIMED=()
for index in "${!CANDIDATES[@]}"; do
  model="${CANDIDATES[$index]}"
  run="${RUNS[$((index + 1))]}"
  chain="$(jobs_needed "$model")"
  trained="$(submit contracts_train "${GPU[@]}" --chain "$chain" -- --stage contracts_sft \
    --run "$run" --set "model.init=$model" --set checkpointing.save_total_limit=2)"
  answered="$(submit contracts_predict "${GPU[@]}" --dependency "$trained" -- --run "$run")"
  timed="$(submit contracts_throughput "${GPU[@]}" --dependency "$answered" -- --run "$run")"
  TIMED+=("$timed")
done
timed="$(submit contracts_throughput "${GPU[@]}" -- --run "$REFERENCE")"
TIMED+=("$timed")
submit contracts_sizes --dependency "$(IFS=:; echo "${TIMED[*]}")" > /dev/null

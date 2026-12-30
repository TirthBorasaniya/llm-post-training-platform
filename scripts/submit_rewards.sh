#!/usr/bin/env bash
# Submit the GRPO runs of the comparison of rewards that have no report yet, one job for each.
# Usage: scripts/submit_rewards.sh [GPU_TYPE]
# configs/contracts/rewards.yaml lists the runs in this order: the original reward, the honest one,
# and the leaky one, which is flawed on purpose to test monitors. The further seeds come last and
# wait until the first runs have ended well. The data job comes before them if its prompts are not
# there. The same command goes on after a failure. All runs need one GPU type, which is h200 unless
# another one is named. Needs SLURM.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
# shellcheck source=jobs/lib.sh
. "$REPO_DIR/jobs/lib.sh"

GPU=(--gpu-type "${1:-h200}")
[ "$(compute_query backend)" = slurm ] ||
  die "without SLURM, run the jobs in section 7 of docs/runbook.md one after the other"
require_no_jobs contracts_reward,contracts_data

eval "$(compute_query shell-env)"
export PLATFORM_ROOT DATA_ROOT CKPT_ROOT
WORK="$(PYTHONPATH="$REPO_DIR/src" "$(bootstrap_python)" scripts/contracts_rewards.py open)"
if [ -z "$WORK" ]; then
  echo "every run has a report in results/contracts/rewards"
  exit
fi

DATA="" # what every run waits for
FIRST="" # what the further seeds wait for
while read -r step about; do
  case "$step" in
    data)
      submit_after "" contracts_data
      DATA="$JOB"
      ;;
    run)
      submit_after "$DATA" contracts_reward "${GPU[@]}" -- --run "$about"
      FIRST="${FIRST:+$FIRST:}$JOB"
      ;;
    seed)
      submit_after "${FIRST:-$DATA}" contracts_reward "${GPU[@]}" -- --run "$about"
      ;;
  esac
done <<< "$WORK"
echo "$SUBMITTED jobs are submitted. When none is left, the same command submits what is missing."

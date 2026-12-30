#!/usr/bin/env bash
# Submit the jobs that the comparison of base models still needs, each after those it builds on.
# Usage: scripts/submit_sizes.sh [GPU_TYPE]
# A check of every candidate in configs/contracts/sizes.yaml comes first. One job per candidate then
# trains, answers, and times it, and stops at once when a check says "stop". After the comparison,
# one job per further seed trains the run that the comparison asks for, or ends at once without one.
# What has a result is left out, so the same command goes on after a failure. Speeds can be compared
# on one GPU type only, which is h200 unless another one is named. Needs SLURM.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
# shellcheck source=jobs/lib.sh
. "$REPO_DIR/jobs/lib.sh"

GPU=(--gpu-type "${1:-h200}")
[ "$(compute_query backend)" = slurm ] ||
  die "without SLURM, run the jobs in section 7 of docs/runbook.md one after the other"

# two jobs that train the same run would write into the same folder
NAMES=contracts_check,contracts_size,contracts_sizes,contracts_throughput
QUEUED="$(squeue --user "$(id -un)" --name "$NAMES" --noheader --format %i | tr '\n' ' ')"
[ -z "$QUEUED" ] ||
  die "wait for these jobs of the comparison, or cancel them with scancel: $QUEUED"

WORK="$(PYTHONPATH="$REPO_DIR/src" "$(bootstrap_python)" scripts/contracts_release.py sizes-open)"
if [ -z "$WORK" ]; then
  echo "the comparison is complete, see results/contracts_sizes.json"
  exit
fi

SUBMITTED=0
# submit a job after others, given as 1:2 or as nothing, and set JOB to its number
# usage: submit JOBS NAME [options] [-- arguments]
submit() {
  local after="$1" name="$2" line
  shift 2
  # a scheduler can limit how many jobs of a user wait
  line="$(scripts/run_job.sh "$name" ${after:+--dependency "$after"} "$@" < /dev/null)" ||
    die "$name was refused. $SUBMITTED jobs are submitted; when they are done, run this again"
  echo "$line"
  JOB="${line##* }"
  SUBMITTED=$((SUBMITTED + 1))
}

CHECKS="" # what the full runs wait for
PARTS="" # what the next comparison waits for
COMPARED="" # what the further seeds wait for
while read -r step about; do
  case "$step" in
    check)
      submit "" contracts_check "${GPU[@]}" -- --init "$about"
      CHECKS="${CHECKS:+$CHECKS:}$JOB"
      ;;
    run)
      submit "$CHECKS" contracts_size "${GPU[@]}" -- --init "$about"
      PARTS="${PARTS:+$PARTS:}$JOB"
      ;;
    speed)
      submit "" contracts_throughput "${GPU[@]}" -- --run "$about"
      PARTS="${PARTS:+$PARTS:}$JOB"
      ;;
    compare)
      submit "$PARTS" contracts_sizes
      COMPARED="$JOB" PARTS=""
      ;;
    seed)
      submit "$COMPARED" contracts_size "${GPU[@]}" -- --seed "$about"
      PARTS="${PARTS:+$PARTS:}$JOB"
      ;;
  esac
done <<< "$WORK"
echo "$SUBMITTED jobs are submitted. When none is left, the same command submits what is missing."

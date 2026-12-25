#!/usr/bin/env bash
# Run a job body on whichever backend the compute config selects.
# Usage: scripts/run_job.sh JOB [--gpus N] [--gpu-type TYPE] [--smoke] [--chain K]
#                           [--time HH:MM:SS] [--dependency JOBID] [--dry-run] [-- args]
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=jobs/lib.sh
. "$REPO_DIR/jobs/lib.sh"

# the config is read with the packages of envs/core.txt, which a new clone does not have yet
BACKEND="$(compute_query backend)" || die "cannot read the compute config. In a new clone, first run:
  uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r envs/core.txt"
case "$BACKEND" in
  slurm) exec "$REPO_DIR/slurm/submit.sh" "$@" ;;
  local) exec "$REPO_DIR/local/run.sh" "$@" ;;
  *) die "unsupported backend" ;;
esac

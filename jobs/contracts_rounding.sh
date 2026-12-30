#!/usr/bin/env bash
# Measure how much of a run's weight change is left after the merge into 16-bit weights.
# Usage: jobs/contracts_rounding.sh RUN...
# Needs no GPU. Reads the starting model, the adapter, and the merged model of every run.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO_DIR"
[ "$#" -gt 0 ] || die "usage: jobs/contracts_rounding.sh RUN..."
for run in "$@"; do
  run_in_env serve-vllm python scripts/contracts_release.py rounding --run "$run"
done

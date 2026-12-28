#!/usr/bin/env bash
# Time the searches of the clause finder on the two cores that a free host gives to a page.
# Usage: jobs/contracts_demo_time.sh --run NAME
# Needs the files that jobs/contracts_demo.sh wrote for the run, and brings their description up to
# date first. That asks the model only for answers that are missing.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO_DIR"
[ "${1:-}" = "--run" ] && [ -n "${2:-}" ] || die "usage: jobs/contracts_demo_time.sh --run NAME"
RUN="$2"
FILES="$PLATFORM_ROOT/contracts-demo/$RUN"
[ -f "$FILES/bundle.json" ] ||
  die "no files in $FILES; first run: scripts/run_job.sh contracts_demo -- --run $RUN"
log_hardware

run_in_env demo python scripts/contracts_demo.py build --name "$RUN" --output "$FILES" --keep
run_in_env demo python scripts/contracts_demo.py time --bundle "$FILES"

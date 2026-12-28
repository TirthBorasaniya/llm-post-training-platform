#!/usr/bin/env bash
# Compare base models of several sizes from their saved answers, without new requests.
# Usage: jobs/contracts_sizes.sh
# Reads configs/contracts/sizes.yaml. Runs that do not exist yet are left out, and the last line
# says which run comes next.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO_DIR"
run_in_env core python scripts/contracts_release.py sizes

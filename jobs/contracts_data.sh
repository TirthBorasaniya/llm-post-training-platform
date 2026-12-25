#!/usr/bin/env bash
# Download CUAD once and write the SFT, GRPO, and probe files for clause extraction.
# Usage: jobs/contracts_data.sh [--limit N]
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO_DIR"
run_in_env train python scripts/contracts.py data "$@"

#!/usr/bin/env bash
# Download CUAD and the base model once, and write the SFT, GRPO, and probe files.
# Usage: jobs/contracts_data.sh [--limit N]
# Needs outbound HTTPS and no GPU. The GPU jobs read everything from $PLATFORM_ROOT afterwards.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO_DIR"
run_in_env train python -m llmplatform.common.models fetch student_base
run_in_env train python scripts/contracts.py data "$@"

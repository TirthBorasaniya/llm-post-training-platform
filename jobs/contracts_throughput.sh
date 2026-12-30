#!/usr/bin/env bash
# Measure how many contracts a GPU answers when only the model limits it, and what one costs.
# Usage: jobs/contracts_throughput.sh --run NAME
# NAME is a run of jobs/contracts_train.sh or a model of configs/models.yaml. Costs can be compared
# only between runs on one GPU type, so give --gpu-type.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO_DIR"
[ "${1:-}" = "--run" ] && [ -n "${2:-}" ] || die "usage: jobs/contracts_throughput.sh --run NAME"
RUN="$2"
MODEL="$MERGED_ROOT/$RUN/merged"
if [ ! -d "$MODEL" ]; then
  MODEL="$(run_in_env serve-vllm python -m llmplatform.common.models fetch "$RUN")"
fi
WINDOWS="$(windows_tokenizer serve-vllm)"

log_hardware
require_price
run_in_env serve-vllm python scripts/contracts.py throughput --name "$RUN" --model "$MODEL" \
  --tokenizer "$WINDOWS"

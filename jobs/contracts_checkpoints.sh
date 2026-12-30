#!/usr/bin/env bash
# Serve every checkpoint of a training run as an adapter on one server and score all of them on
# the validation contracts.
# Usage: jobs/contracts_checkpoints.sh --run NAME [--answers-only]
# NAME is a run of jobs/contracts_train.sh, finished or not. A stopped job continues. With
# --answers-only the answers are saved for another command to report.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO_DIR"

[ "${1:-}" = "--run" ] && [ -n "${2:-}" ] ||
  die "usage: jobs/contracts_checkpoints.sh --run NAME [--answers-only]"
RUN="$2"
shift 2

log_hardware
require_price
# assigned first, so that an error stops the job
WINDOWS="$(windows_tokenizer serve-vllm)"
LINES_OUT="$(run_in_env serve-vllm python scripts/contracts_release.py server-args --run "$RUN")"
SERVER=()
while IFS= read -r line; do
  SERVER+=("$line")
done <<< "$LINES_OUT"
run_in_env serve-vllm python -m llmplatform.serve.launch --engine vllm "${SERVER[@]}" \
  --max-model-len 4096 --mem-fraction 0.85 --log "logs/contracts_checkpoints_${RUN//\//_}.log" -- \
  python scripts/contracts_release.py checkpoints --run "$RUN" --base-url '{openai_url}' \
  --tokenizer "$WINDOWS" "$@"

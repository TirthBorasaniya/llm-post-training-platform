#!/usr/bin/env bash
# Answer the test questions with the release in use: base model and adapter, as it is served.
# Usage: jobs/contracts_test.sh --release NAME
# Nothing is scored here; "scripts/contracts_release.py test --release NAME" does that once,
# with the hand-off. A stopped job continues.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO_DIR"

[ "${1:-}" = "--release" ] && [ -n "${2:-}" ] || die "usage: jobs/contracts_test.sh --release NAME"
RELEASE="$2"

log_hardware
require_price
# assigned first, so that an error stops the job
WINDOWS="$(windows_tokenizer serve-vllm)"
LINES_OUT="$(run_in_env serve-vllm python scripts/contracts_release.py release-args \
  --release "$RELEASE")"
SERVER=()
while IFS= read -r line; do
  SERVER+=("$line")
done <<< "$LINES_OUT"
run_in_env serve-vllm python -m llmplatform.serve.launch --engine vllm "${SERVER[@]}" \
  --max-model-len 4096 --mem-fraction 0.85 --log "logs/contracts_test_$RELEASE.log" -- \
  python scripts/contracts_release.py test-answers --release "$RELEASE" \
  --base-url '{openai_url}' --tokenizer "$WINDOWS"

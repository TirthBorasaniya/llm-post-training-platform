#!/usr/bin/env bash
# Load test of two releases: contracts per minute, then a switch and a rollback under load.
# Usage: jobs/contracts_load.sh --release NAME --next NAME
# Both are releases made by "scripts/contracts_release.py package". The release in use stays.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO_DIR"

RELEASE=""
NEXT=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --release) RELEASE="$2"; shift 2 ;;
    --next) NEXT="$2"; shift 2 ;;
    *) die "unknown option $1" ;;
  esac
done
[ -n "$RELEASE" ] && [ -n "$NEXT" ] || die "usage: jobs/contracts_load.sh --release NAME --next NAME"

log_hardware
require_price
# assigned first, so that an error stops the job
WINDOWS="$(windows_tokenizer serve-vllm)"
LINES_OUT="$(run_in_env serve-vllm python scripts/contracts_release.py release-args \
  --release "$RELEASE" --next "$NEXT")"
SERVER=()
while IFS= read -r line; do
  SERVER+=("$line")
done <<< "$LINES_OUT"
# the server listens on this machine only, so loading adapters by request is not exposed
run_in_env serve-vllm python -m llmplatform.serve.launch --engine vllm "${SERVER[@]}" \
  --env VLLM_ALLOW_RUNTIME_LORA_UPDATING=True --env VLLM_SERVER_DEV_MODE=1 \
  --max-model-len 4096 --mem-fraction 0.85 --log logs/contracts_load.log -- \
  python scripts/contracts_release.py load-test --release "$RELEASE" --next "$NEXT" \
  --base-url '{openai_url}' --tokenizer "$WINDOWS"

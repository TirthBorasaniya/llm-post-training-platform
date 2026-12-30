#!/usr/bin/env bash
# Serve a model with vLLM, answer every clause question of a split, and score the answers.
# Usage: jobs/contracts_predict.sh --run NAME [--split validation|test] [--release NAME]
# NAME is a run of jobs/contracts_train.sh or a model of configs/models.yaml, such as base_1_5b.
# The test split needs --release and is opened once per release, here only for untrained models;
# jobs/contracts_test.sh tests a release. A stopped job continues.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO_DIR"

RUN=""
SPLIT="validation"
RELEASE=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --run) RUN="$2"; shift 2 ;;
    --split) SPLIT="$2"; shift 2 ;;
    --release) RELEASE=(--release "$2"); shift 2 ;;
    *) die "unknown option $1" ;;
  esac
done
[ -n "$RUN" ] || die "usage: jobs/contracts_predict.sh --run NAME [--split SPLIT] [--release NAME]"
MODEL="$MERGED_ROOT/$RUN/merged"
if [ ! -d "$MODEL" ]; then
  MODEL="$(run_in_env serve-vllm python -m llmplatform.common.models fetch "$RUN")"
fi

log_hardware
require_price
# assigned first, so that an error stops the job
WINDOWS="$(windows_tokenizer serve-vllm)"
run_in_env serve-vllm python -m llmplatform.serve.launch --engine vllm --model "$MODEL" \
  --served-model-name "$RUN" --max-model-len 4096 --mem-fraction 0.85 \
  --log "logs/contracts_${RUN}_${SPLIT}.log" -- \
  python scripts/contracts.py predict --name "$RUN" --base-url '{openai_url}' \
  --tokenizer "$WINDOWS" --split "$SPLIT" ${RELEASE[@]+"${RELEASE[@]}"}
run_in_env core python scripts/contracts.py score --name "$RUN" --split "$SPLIT" \
  ${RELEASE[@]+"${RELEASE[@]}"}

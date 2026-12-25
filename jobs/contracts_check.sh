#!/usr/bin/env bash
# Run every clause extraction path for a few steps and project the time of the full runs.
# Usage: jobs/contracts_check.sh
# Run this first on a new machine. It writes results/contracts_speed.json and no model to keep;
# "python scripts/contracts.py plan" reads the result.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO_DIR"

# 10 warm-up steps are not measured; the 50 after them contain one GRPO probe, as in a full run
STEPS=60
SHARED=(--set data.file=contracts/contracts_sft_shared.jsonl --set data.format=answers
  --set lengths.max_length=4096)
SHORT=(--set "optim.max_steps=$STEPS" --set checkpointing.save_steps=25 --set tracking.enabled=false)
[ -f "$DATA_ROOT/contracts/manifest.json" ] || die "run the contracts_data job first"

log_hardware
require_price
bash jobs/contracts_train.sh --stage contracts_sft --run check/contracts_sft "${SHORT[@]}"
bash jobs/contracts_train.sh --stage contracts_sft --run check/contracts_sft_shared \
  "${SHARED[@]}" "${SHORT[@]}"
# from the base model, because no SFT model exists yet, and without the stop rule
bash jobs/contracts_train.sh --stage contracts_grpo --run check/contracts_grpo \
  --set model.init=base_1_5b --set grpo.probe.max_recall_drop=1.0 "${SHORT[@]}"
MODEL="$CKPT_ROOT/check/contracts_sft/merged"
run_in_env serve-vllm python -m llmplatform.serve.launch --engine vllm --model "$MODEL" \
  --served-model-name check --max-model-len 4096 --mem-fraction 0.85 --log logs/contracts_check.log \
  -- python scripts/contracts.py predict --name check --base-url '{openai_url}' \
  --tokenizer "$MODEL" --limit 8
run_in_env core python scripts/contracts.py speed

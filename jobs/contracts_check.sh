#!/usr/bin/env bash
# Run every clause extraction path for a few steps and project the time of the full runs.
# Usage: jobs/contracts_check.sh [--init NAME]
# --init checks only the SFT of another base model of configs/models.yaml, for the comparison of
# sizes, and writes results/contracts/speed/NAME.json. Under SLURM the model is kept on the node.
# Run this first on a new machine. It writes results/contracts_speed.json and no model to keep;
# "python scripts/contracts.py plan" reads the result. Run again, it takes over the finished parts
# that were measured on the same GPU type with the same settings, data, and pins.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO_DIR"

# 10 warm-up steps are not measured; the 50 after them contain one GRPO probe, as in a full run.
# Everything that is not named here has the setting of a full run, tracking included, so that the
# check fails where a full run would
STEPS=60
INIT=""
if [ "${1:-}" = "--init" ] && [ -n "${2:-}" ]; then
  INIT="$2"
elif [ "$#" -gt 0 ]; then
  die "usage: jobs/contracts_check.sh [--init NAME]"
fi
SHARED=(--set data.file=contracts/contracts_sft_shared.jsonl --set data.format=answers
  --set lengths.max_length=4096)
SHORT=(--set "optim.max_steps=$STEPS" --set checkpointing.save_steps=25)
MANIFEST="$DATA_ROOT/contracts/manifest.json"
[ -f "$MANIFEST" ] || die "run the contracts_data job first"
RUNS=()

# set RUN to the folder of a part and STATE to "finished" or "open"
# usage: claim NAME ENVIRONMENT [--input FILE ...] -- SETTING ...
claim() {
  local name="$1" pins="envs/$2.txt" line
  shift 2
  line="$(run_in_env core python scripts/contracts.py check-part --name "$name" \
    --input "$pins" --input "$MANIFEST" "$@")"
  STATE="${line%% *}" RUN="${line#* }"
  log "part $name: $STATE, $RUN"
}

# usage: train_part NAME STAGE ENVIRONMENT SETTING ...
train_part() {
  local name="$1" stage="$2" env_name="$3"
  shift 3
  claim "$name" "$env_name" --input "configs/train/$stage.yaml" -- "$@"
  RUNS+=("$RUN")
  if [ "$STATE" = open ]; then
    bash jobs/contracts_train.sh --stage "$stage" --run "$RUN" --fresh "$@"
  elif [ ! -d "$MERGED_ROOT/$RUN/merged" ]; then
    # only merges: the job that trained stopped before that, or its node had the merged model
    bash jobs/contracts_train.sh --stage "$stage" --run "$RUN" "$@"
  fi
}

log_hardware
require_price
if [ -n "$INIT" ]; then
  use_node_disk
  fetch_model "$INIT"
  # no checkpoint before the last step: a slow shared disk takes a minute or two to write one of a
  # large model, and twice in 50 steps would look like slow training
  train_part "contracts_sft-$INIT" contracts_sft train --set "model.init=$INIT" \
    --set "optim.max_steps=$STEPS" --set "checkpointing.save_steps=$STEPS"
else
  train_part contracts_sft contracts_sft train "${SHORT[@]}"
  train_part contracts_sft_shared contracts_sft train "${SHARED[@]}" "${SHORT[@]}"
  # from the SFT model of the first part, as a full run starts from the full SFT model: the base
  # model finds almost no clause, which teaches GRPO nothing but "none". The guard only records,
  # because a speed needs all steps; the plan says what it would have done
  train_part contracts_grpo contracts_grpo "$(pick_env grpo train)" \
    --set "model.init=run:${RUNS[0]}" --set grpo.probe.enforce=false \
    --set grpo.probe.compare_windows=64 "${SHORT[@]}"
fi

SERVER=(--max-model-len 4096 --mem-fraction 0.85)
CONTRACTS=8
claim answers serve-vllm -- "${RUNS[0]}" "${SERVER[@]}" "$CONTRACTS"
ANSWERS="check-$(basename "$RUN")"
MODEL="$MERGED_ROOT/${RUNS[0]}/merged"
WINDOWS="$(windows_tokenizer serve-vllm)"
if [ "$STATE" = open ]; then
  run_in_env serve-vllm python -m llmplatform.serve.launch --engine vllm --model "$MODEL" \
    --served-model-name "$ANSWERS" "${SERVER[@]}" \
    --log "logs/contracts_check${INIT:+_$INIT}.log" \
    -- python scripts/contracts.py predict --name "$ANSWERS" --base-url '{openai_url}' \
    --tokenizer "$WINDOWS" --limit "$CONTRACTS"
  run_in_env core python scripts/contracts.py check-part --finish "$RUN"
fi
if [ -n "$INIT" ]; then
  # the way without a server, which the cost of a contract is measured with
  run_in_env serve-vllm python scripts/contracts.py throughput --name "$ANSWERS" \
    --model "$MODEL" --tokenizer "$WINDOWS" --limit "$CONTRACTS"
fi
run_in_env core python scripts/contracts.py speed --runs "${RUNS[@]}" --answers "$ANSWERS" \
  ${INIT:+--init "$INIT"}

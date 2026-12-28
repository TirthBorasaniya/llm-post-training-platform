#!/usr/bin/env bash
# Sourced by every job body: storage paths, secrets, environment selection, and helpers.
# Works unchanged under a SLURM allocation and on a single machine.

JOBS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$JOBS_DIR/.." && pwd)"
export REPO_DIR
# shellcheck source=jobs/lib.sh
. "$JOBS_DIR/lib.sh"
set -euo pipefail

export PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

# secrets live outside the repository and are never synced
PLATFORM_ENV_FILE="${PLATFORM_ENV_FILE:-$HOME/.llmplatform.env}"
if [ -f "$PLATFORM_ENV_FILE" ]; then
  set -a
  # shellcheck disable=SC1090
  . "$PLATFORM_ENV_FILE"
  set +a
fi

eval "$(compute_query shell-env)"
export PLATFORM_ROOT ENV_ROOT HF_HOME DATA_ROOT CKPT_ROOT MODEL_ROOT
# the GGUF job builds llama.cpp here, and variant evaluation serves from it
export LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$PLATFORM_ROOT/llama.cpp}"
mkdir -p "$ENV_ROOT" "$HF_HOME" "$DATA_ROOT" "$CKPT_ROOT" "$MODEL_ROOT" "$REPO_DIR/logs"

# package and compile caches grow to tens of GB, more than a home directory quota allows
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$PLATFORM_ROOT/cache}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$PLATFORM_ROOT/python}"

export TOKENIZERS_PARALLELISM=false
export NUM_GPUS="${LLMPLATFORM_GPUS:-1}"

# job bodies send requests to servers on this node; a proxy of the cluster cannot reach them
no_proxy="${no_proxy:-${NO_PROXY:-}}"
NO_PROXY="${NO_PROXY:-$no_proxy}"
for host in 127.0.0.1 localhost ::1; do
  case ",$no_proxy," in *",$host,"*) ;; *) no_proxy="${no_proxy:+$no_proxy,}$host" ;; esac
  case ",$NO_PROXY," in *",$host,"*) ;; *) NO_PROXY="${NO_PROXY:+$NO_PROXY,}$host" ;; esac
done
unset host
export no_proxy NO_PROXY

# run a command inside a named environment: a virtual environment, else an Apptainer image
run_in_env() {
  local env_name="$1"
  shift
  if [ -x "$ENV_ROOT/$env_name/bin/python" ]; then
    (
      # shellcheck disable=SC1090
      . "$ENV_ROOT/$env_name/bin/activate"
      export LLMPLATFORM_ENV_MODE=venv
      "$@"
    )
  elif [ -f "$ENV_ROOT/$env_name.sif" ]; then
    export APPTAINERENV_LLMPLATFORM_ENV_MODE=apptainer
    apptainer exec --nv --bind "$REPO_DIR" --bind "$PLATFORM_ROOT" \
      --pwd "$REPO_DIR" "$ENV_ROOT/$env_name.sif" "$@"
  else
    die "environment '$env_name' not found under $ENV_ROOT; run: scripts/run_job.sh setup_envs"
  fi
}

# print the folder of the tokenizer that cuts the contracts into windows, for an environment. It is
# that of the small base model for every model, so that all of them answer the same questions
windows_tokenizer() {
  run_in_env "$1" python -m llmplatform.common.models fetch student_base
}

# print the first environment name that exists, for jobs with an optional faster environment
pick_env() {
  local candidate
  for candidate in "$@"; do
    if [ -x "$ENV_ROOT/$candidate/bin/python" ] || [ -f "$ENV_ROOT/$candidate.sif" ]; then
      echo "$candidate"
      return 0
    fi
  done
  die "none of these environments exist: $*"
}

# fail early when a secret that a stage needs is missing, without printing it
require_secret() {
  local name
  for name in "$@"; do
    [ -n "${!name:-}" ] || die "$name is not set; add it to $PLATFORM_ENV_FILE"
  done
}

# fail at the start, not after hours, when the results of this GPU could not be written
require_price() {
  compute_query check-price
}

# record node, GPU, driver, and CUDA details at the top of the job log
log_hardware() {
  log "host=$(hostname) gpus_requested=$NUM_GPUS backend=$COMPUTE_BACKEND"
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
  fi
}

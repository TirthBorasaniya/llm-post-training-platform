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
# HF_HOME can move to the node of a job, see use_node_disk
SHARED_HF_HOME="$HF_HOME"
# the GGUF job builds llama.cpp here, and variant evaluation serves from it
export LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$PLATFORM_ROOT/llama.cpp}"
mkdir -p "$ENV_ROOT" "$HF_HOME" "$DATA_ROOT" "$CKPT_ROOT" "$MODEL_ROOT" "$REPO_DIR/logs"

# package and compile caches grow to tens of GB, more than a home directory quota allows
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$PLATFORM_ROOT/cache}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$PLATFORM_ROOT/python}"

# Base models are in HF_HOME, and the merged model of a run is in MERGED_ROOT/<run>/merged. A job
# that calls use_node_disk has both on its node, and so have the job scripts that it runs
if [ -n "${LLMPLATFORM_NODE_DIR:-}" ]; then
  HF_HOME="$LLMPLATFORM_NODE_DIR/hf"
fi
export MERGED_ROOT="${LLMPLATFORM_NODE_DIR:-$CKPT_ROOT}"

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
      ${LLMPLATFORM_NODE_DIR:+--bind "$LLMPLATFORM_NODE_DIR"} \
      --pwd "$REPO_DIR" "$ENV_ROOT/$env_name.sif" "$@"
  else
    die "environment '$env_name' not found under $ENV_ROOT; run: scripts/run_job.sh setup_envs"
  fi
}

# keep the models of this job on a disk of its node: the shared disk of a cluster can take most of
# an hour to read one. The folder is removed when the job ends. On a single machine nothing changes,
# because its storage root is not on a shared disk
use_node_disk() {
  # a base model of up to 18 GB, its merged copy, and what the download caches
  local free need=50
  if [ "$COMPUTE_BACKEND" != slurm ] || [ -n "${LLMPLATFORM_NODE_DIR:-}" ]; then
    return 0
  fi
  # not TMPDIR, which can be that of the machine that submitted the job
  LLMPLATFORM_NODE_DIR="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/llmplatform-XXXXXX")"
  trap 'rm -rf "${LLMPLATFORM_NODE_DIR:?}" || log "could not remove $LLMPLATFORM_NODE_DIR"' EXIT
  free="$(df -Pk "$LLMPLATFORM_NODE_DIR" | awk 'NR == 2 {print int($4 / 1000000)}')"
  [ "$free" -ge "$need" ] || die "the models need $need GB on a disk of the node, and $(hostname)" \
    "has $free GB in ${SLURM_TMPDIR:-/tmp}; SLURM_TMPDIR can name another disk"
  export LLMPLATFORM_NODE_DIR HF_HOME="$LLMPLATFORM_NODE_DIR/hf" MERGED_ROOT="$LLMPLATFORM_NODE_DIR"
  log "models are kept in $LLMPLATFORM_NODE_DIR, which has $free GB"
}

# download a model of configs/models.yaml at its pinned revision, unless it is there already. A
# failure would cost the job its place in the queue, so there are three attempts
fetch_model() {
  local folder pause
  for pause in 20 60 0; do
    if folder="$(run_in_env train python -m llmplatform.common.models fetch "$1")"; then
      log "$1: $folder, $(du -shL "$folder" | cut -f1)"
      return 0
    fi
    # the last attempt uses plain HTTPS, in case the network blocks the faster protocol
    [ "$pause" -ne 60 ] || export HF_HUB_DISABLE_XET=1
    sleep "$pause"
  done
  die "cannot download $1"
}

# copy the merged model of a run to the disk of the node, where every step of the job then reads it.
# Without use_node_disk the model stays where it is
copy_merged() {
  local from="$CKPT_ROOT/$1/merged" to="$MERGED_ROOT/$1/merged"
  if [ "$from" = "$to" ] || [ -d "$to" ]; then
    return 0
  fi
  log "copying $from to $to"
  mkdir -p "$to"
  cp "$from"/* "$to/"
}

# print the folder of the tokenizer that cuts the contracts into windows, for an environment. It is
# that of the small base model for every model, so that all of them answer the same questions. The
# whole model is on the shared disk since the data job, and only its small files are read
windows_tokenizer() {
  run_in_env "$1" env HF_HOME="$SHARED_HF_HOME" \
    python -m llmplatform.common.models fetch student_base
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

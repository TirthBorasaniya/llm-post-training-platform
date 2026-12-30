#!/usr/bin/env bash
# Create the isolated Python environments, one per requirement file in envs/.
# Usage: jobs/setup_envs.sh [--apptainer-fallback] [env ...]
# Environments conflict on pins, so each gets its own virtual environment under $ENV_ROOT.
# Nothing is installed when the NVIDIA driver is too old for the CUDA version of an environment.
# An installed environment is ready only when everything that its jobs import loads.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"

REQUIRED_ENVS=(core train distill eval quantize demo serve-sglang serve-vllm)
OPTIONAL_ENVS=(distill-vllm eval-vllm grpo monitor)
PYTHON_VERSION="3.11"
USE_FALLBACK=0
TARGETS=()

for arg in "$@"; do
  case "$arg" in
    --apptainer-fallback) USE_FALLBACK=1 ;;
    -h | --help)
      sed -n '2,6p' "${BASH_SOURCE[0]}"
      exit 0
      ;;
    *) TARGETS+=("$arg") ;;
  esac
done
if [ "${#TARGETS[@]}" -eq 0 ]; then
  TARGETS=("${REQUIRED_ENVS[@]}" "${OPTIONAL_ENVS[@]}")
fi

# tens of GB would be installed for nothing otherwise
compute_query check-driver "${TARGETS[@]}" || die "nothing was installed"

is_optional() {
  local name
  for name in "${OPTIONAL_ENVS[@]}"; do
    [ "$name" = "$1" ] && return 0
  done
  return 1
}

create_env() {
  local name="$1" req="$REPO_DIR/envs/$1.txt" dest="$ENV_ROOT/$1"
  [ -f "$req" ] || die "missing requirement file $req"
  if command -v uv >/dev/null 2>&1; then
    uv venv --python "$PYTHON_VERSION" --allow-existing "$dest"
    # also removes packages of earlier pins; libraries of two CUDA versions must not mix
    uv pip sync --python "$dest/bin/python" "$req"
  else
    "python$PYTHON_VERSION" -m venv --clear "$dest"
    # the pins are complete; pip would add the packages that were left out on purpose
    "$dest/bin/python" -m pip install --no-deps -r "$req"
  fi
}

# FlashInfer publishes its kernels separately; without them vLLM compiles or skips them when a
# server starts, which takes minutes and can fail on a node without a compiler
install_kernels() {
  run_in_env "$1" python -m vllm.entrypoints.cli.main download-kernels ||
    log "environment $1 has no finished FlashInfer kernels; servers start more slowly"
}

# pull the official container for a serving environment when pip install fails
pull_image() {
  local name="$1" image
  image="$(awk -v n="$name" '$1 == n {print $2}' "$REPO_DIR/envs/images.txt")"
  [ -n "$image" ] || return 1
  command -v apptainer >/dev/null 2>&1 || return 1
  apptainer pull --force "$ENV_ROOT/$name.sif" "$image"
}

BROKEN=()
for name in "${TARGETS[@]}"; do
  log "creating environment $name"
  if create_env "$name"; then
    kind="virtual environment"
  elif [ "$USE_FALLBACK" -eq 1 ] && pull_image "$name"; then
    kind="apptainer image"
  elif is_optional "$name"; then
    log "optional environment $name skipped"
    continue
  else
    die "environment $name failed to install; retry with --apptainer-fallback for serving environments"
  fi
  # the other environments are still checked, so that one run shows everything that is wrong
  if ! run_in_env "$name" python -m llmplatform.common.entry_points "$name"; then
    BROKEN+=("$name")
    continue
  fi
  case "$kind-$name" in
    virtual*-grpo | virtual*-vllm) install_kernels "$name" ;;
  esac
  log "environment $name ready ($kind)"
done
[ "${#BROKEN[@]}" -eq 0 ] || die "these environments were installed but do not load: ${BROKEN[*]}"

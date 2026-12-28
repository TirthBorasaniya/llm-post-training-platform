#!/usr/bin/env bash
# Build the files of the clause finder from a merged model, score its 4-bit model on validation, fit
# the threshold that the page uses, and compare the scores with those of the full model.
# Usage: jobs/contracts_demo.sh --run NAME
# Needs outbound HTTPS once and no GPU. The same command continues a stopped job: a finished model
# file and saved answers are kept.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO_DIR"
[ "${1:-}" = "--run" ] && [ -n "${2:-}" ] || die "usage: jobs/contracts_demo.sh --run NAME"
RUN="$2"
log_hardware

# llama.cpp would end with "Illegal instruction" on an older processor
if [ -r /proc/cpuinfo ] && ! grep -qw avx2 /proc/cpuinfo; then
  die "the processor of this node has no AVX2; submit again, or ask for newer nodes in slurm.extra_args"
fi

if [ ! -f "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" ]; then
  TAG="$(run_in_env demo python scripts/quantize.py list llama-cpp-tag)"
  git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp "$LLAMA_CPP_DIR"
fi

CPUS="${SLURM_CPUS_PER_TASK:-$(nproc 2>/dev/null || echo 4)}"
FILES="$PLATFORM_ROOT/contracts-demo/$RUN"
KEEP=()
# written last, so it stands for a finished build
if [ -f "$FILES/bundle.json" ]; then
  log "keeping the model file in $FILES"
  KEEP=(--keep)
fi
build() {
  run_in_env demo python scripts/contracts_demo.py build --name "$RUN" --output "$FILES" \
    --llama-cpp-dir "$LLAMA_CPP_DIR" --threads "$((CPUS < 8 ? CPUS : 8))" "$@"
}
build ${KEEP[@]+"${KEEP[@]}"}
run_in_env demo python scripts/contracts_demo.py score --bundle "$FILES" --cpus "$CPUS"
run_in_env demo python scripts/contracts_demo.py threshold --bundle "$FILES" --cpus "$CPUS"
# the description and the finished examples take over the threshold
build --keep
run_in_env demo python scripts/contracts_demo.py compare --bundle "$FILES"

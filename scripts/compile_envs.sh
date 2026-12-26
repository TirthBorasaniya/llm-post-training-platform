#!/usr/bin/env bash
# Regenerate the pinned requirement files in envs/ from their .in sources.
# Usage: scripts/compile_envs.sh [env ...]   (default: every .in file)
# Resolution targets Linux x86_64 with Python 3.11, the platform of the training and serving hosts.
# Versions in an existing .txt file are kept unless the .in file rules them out.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR/envs"

DEFAULT_PLATFORM="x86_64-manylinux_2_28"
# SGLang publishes wheels only for newer glibc baselines
platform_for() {
  case "$1" in
    serve-sglang) echo "x86_64-manylinux_2_34" ;;
    *) echo "$DEFAULT_PLATFORM" ;;
  esac
}

# options that keep a package out although a requirement asks for it
excludes_for() {
  case "$1" in
    grpo | serve-vllm) echo "--excludes cuda12-excludes.txt" ;;
  esac
}

TARGETS=("$@")
if [ "${#TARGETS[@]}" -eq 0 ]; then
  for file in *.in; do
    TARGETS+=("${file%.in}")
  done
fi

for name in "${TARGETS[@]}"; do
  echo "compiling $name"
  # shellcheck disable=SC2046
  uv pip compile "$name.in" --python-version 3.11 --python-platform "$(platform_for "$name")" \
    $(excludes_for "$name") --no-header --no-annotate --emit-find-links -o "$name.txt"
done

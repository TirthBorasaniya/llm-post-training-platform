#!/usr/bin/env bash
# Download models of configs/models.yaml at their pinned revision, so that GPU jobs find them.
# Usage: jobs/fetch_models.sh NAME...
# Needs outbound HTTPS and no GPU. A model that is already there is not downloaded again.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO_DIR"
[ "$#" -gt 0 ] || die "usage: jobs/fetch_models.sh NAME..."
for name in "$@"; do
  FOLDER="$(run_in_env train python -m llmplatform.common.models fetch "$name")"
  log "$name: $FOLDER, $(du -shL "$FOLDER" | cut -f1)"
done

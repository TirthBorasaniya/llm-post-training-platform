#!/usr/bin/env bash
# Install the pinned kubeconform release into ./.cache/bin after checking its SHA-256.
# Usage: scripts/install_kubeconform.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="v0.8.0"
BIN_DIR="$REPO_DIR/.cache/bin"

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64)
    PLATFORM="linux-amd64"
    SHA256="9bc2bffbf71f261128533edaf912153948b7ff238f9a531ae6d34466ec287883" # pragma: allowlist secret
    ;;
  Linux-aarch64 | Linux-arm64)
    PLATFORM="linux-arm64"
    SHA256="1f53fc8e81258197a35e8603054162a5af1de8c5af13746c71ab680d9534ed87" # pragma: allowlist secret
    ;;
  Darwin-arm64)
    PLATFORM="darwin-arm64"
    SHA256="f84f4dfbebf4a6b0b230385fa065a39ea35e02608c2b50d025dcf64775a69d67" # pragma: allowlist secret
    ;;
  Darwin-x86_64)
    PLATFORM="darwin-amd64"
    SHA256="71dbc87ac9f24099a62b93570e65aa06312ba6ac8aea63b7f86e9d999edf5a92" # pragma: allowlist secret
    ;;
  *)
    echo "error: no pinned kubeconform for $(uname -s) $(uname -m)" >&2
    exit 1
    ;;
esac

mkdir -p "$BIN_DIR"
ARCHIVE="$BIN_DIR/kubeconform-$VERSION-$PLATFORM.tar.gz"
curl -fsSL --retry 5 --retry-all-errors -o "$ARCHIVE" \
  "https://github.com/yannh/kubeconform/releases/download/$VERSION/kubeconform-$PLATFORM.tar.gz"
if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL="$(sha256sum "$ARCHIVE" | cut -d ' ' -f 1)"
else
  ACTUAL="$(shasum -a 256 "$ARCHIVE" | cut -d ' ' -f 1)"
fi
if [ "$ACTUAL" != "$SHA256" ]; then
  echo "error: checksum mismatch for $ARCHIVE" >&2
  exit 1
fi
tar -xzf "$ARCHIVE" -C "$BIN_DIR" kubeconform
echo "installed kubeconform $VERSION in $BIN_DIR"

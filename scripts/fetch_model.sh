#!/usr/bin/env bash
# fetch_model.sh
# ---------------------------------------------------------------------------
# Download a model checkpoint from GitHub Releases into
# ML/models/vimaan_nlu_model_best/. Weights are NOT stored in the git repo;
# see docs/MODEL_DISTRIBUTION.md.
#
# Usage:  scripts/fetch_model.sh [version]
#         scripts/fetch_model.sh v28     the command model
#         scripts/fetch_model.sh q2      the question model
#         scripts/fetch_model.sh         the newest command model (model-v*)
#
# Uses the GitHub CLI (gh) when it is installed and logged in; otherwise the
# public release URL with curl (a version must then be given).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$REPO_ROOT/ML/models/vimaan_nlu_model_best"
REPO_SLUG="$(git -C "$REPO_ROOT" remote get-url origin 2>/dev/null \
  | sed -E 's#(git@github.com:|https://github.com/)##; s#\.git$##')"
[[ "$REPO_SLUG" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] || REPO_SLUG="hasnainrazaa03/Project-Vimaan"
mkdir -p "$DEST"

have_gh() { command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; }

VERSION="${1:-}"
if [ -z "$VERSION" ]; then
  have_gh || { echo "error: give a version (e.g. v28), or install and log in to gh" >&2; exit 1; }
  # The newest command model by number: model-v28 beats model-v9, and a
  # question model (model-q*) is only fetched by name.
  VERSION="$(gh release list --repo "$REPO_SLUG" --limit 100 \
    | grep -oE 'model-v[0-9]+' | sed 's/^model-//' | sort -uV | tail -1)"
  [ -n "$VERSION" ] || { echo "error: no model-v* release found" >&2; exit 1; }
  echo "Newest command model: $VERSION"
fi
TAG="model-$VERSION"
ASSET="vimaan-nlu-$VERSION.tar.gz"

TMP="$(mktemp -d)"
trap 'rm -r "$TMP"' EXIT
echo "Downloading $TAG ..."
if have_gh; then
  gh release download "$TAG" --repo "$REPO_SLUG" --dir "$TMP" --pattern '*.tar.gz'
else
  curl -fL --progress-bar -o "$TMP/$ASSET" \
    "https://github.com/$REPO_SLUG/releases/download/$TAG/$ASSET"
fi
ARCHIVE="$(ls "$TMP"/*.tar.gz | head -1)"
echo "Extracting $(basename "$ARCHIVE") -> $DEST"
tar -xzf "$ARCHIVE" -C "$DEST"
echo "Done. Installed $TAG into $DEST/$VERSION"

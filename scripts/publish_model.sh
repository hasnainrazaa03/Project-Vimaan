#!/usr/bin/env bash
# publish_model.sh
# ---------------------------------------------------------------------------
# Publish a trained model checkpoint as a GitHub Release asset.
#
# Weights live ONLY locally (ML/models/** is gitignored) and are distributed
# via GitHub Releases instead of Git LFS — see docs/MODEL_DISTRIBUTION.md.
#
# Usage:  scripts/publish_model.sh <version> [notes.md]
#         e.g. scripts/publish_model.sh v28 notes-v28.md
# Requires: gh (authenticated), tar, python3.
#
# The archive is packed from a copy whose train_manifest.json has its local
# paths made relative to the repo: the trainer records absolute paths, with the
# machine's user name in them, and the release is public. The model files are
# packed unchanged. A model release never takes GitHub's "Latest" label: that is
# the newest code release (v0.2.0 on). fetch_model.sh finds the newest command
# model by its number, not by the label.
#
# The models are released under Apache 2.0, as distilbert-base-uncased (their
# base) is: the archive gets LICENSE (LICENSE-MODELS) and MODEL_CARD.md, and
# scripts/model_docs.py adds both to the release and its notes.
set -euo pipefail

VERSION="${1:?usage: publish_model.sh <version, e.g. v28> [notes.md]}"
NOTES="${2:-}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_PARENT="$REPO_ROOT/ML/models/vimaan_nlu_model_best"
MODEL_DIR="$MODELS_PARENT/$VERSION"

[ -d "$MODEL_DIR" ] || { echo "error: model dir not found: $MODEL_DIR" >&2; exit 1; }

case "$VERSION" in
  q*) KIND="question model" ;;
  *) KIND="command model" ;;
esac
TAG="model-$VERSION"
TMP="$(mktemp -d)"
trap 'rm -r "$TMP"' EXIT
ARCHIVE="$TMP/vimaan-nlu-$VERSION.tar.gz"

echo "Packing $MODEL_DIR"
cp -Rp "$MODEL_DIR" "$TMP/$VERSION"
cp "$REPO_ROOT/LICENSE-MODELS" "$TMP/$VERSION/LICENSE"
python3 "$REPO_ROOT/scripts/model_docs.py" card "$VERSION" -o "$TMP/$VERSION/MODEL_CARD.md"
if [ -f "$TMP/$VERSION/train_manifest.json" ]; then
  python3 - "$TMP/$VERSION/train_manifest.json" "$REPO_ROOT/" <<'EOF'
import sys
path, root = sys.argv[1], sys.argv[2]
text = open(path).read()
open(path, "w").write(text.replace(root, ""))
EOF
fi
if grep -rq "$HOME" "$TMP/$VERSION" --include='*.json'; then
  echo "error: a local path is still in the model's metadata; not publishing" >&2
  exit 1
fi
tar -czf "$ARCHIVE" -C "$TMP" "$VERSION"
echo "Archive: $ARCHIVE ($(du -h "$ARCHIVE" | cut -f1))"

if gh release view "$TAG" >/dev/null 2>&1; then
  echo "Release $TAG exists — uploading asset (clobber)."
  gh release upload "$TAG" "$ARCHIVE" --clobber
else
  echo "Creating release $TAG."
  if [ -n "$NOTES" ]; then
    gh release create "$TAG" "$ARCHIVE" --title "Vimaan $KIND $VERSION" --notes-file "$NOTES" \
      --latest=false
  else
    gh release create "$TAG" "$ARCHIVE" --title "Vimaan $KIND $VERSION" --latest=false \
      --notes "Vimaan's $KIND ($VERSION). Install with: scripts/fetch_model.sh $VERSION"
  fi
fi
python3 "$REPO_ROOT/scripts/model_docs.py" upload "$VERSION"
echo "Done: $TAG"

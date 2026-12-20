#!/usr/bin/env bash
# Share trained model bundles through a GitHub Release instead of git (models/ is not in git).
#
#   make model-pack VERSIONS="v5 v1"    # dist/churn-model-<v>.tar.gz + deploy/model-release.sha256
#   make model-install                  # verify and unpack every archive found in dist/
#
# The repository is private, so the archives are downloaded by a signed-in collaborator:
# from the release page in a browser (save them into dist/), or with `gh release download`.
# `model-install` checks each archive against deploy/model-release.sha256 (in git) before
# unpacking it into models/, and never overwrites a bundle that is already there.
set -euo pipefail
cd "$(dirname "$0")/.."
SUMS=deploy/model-release.sha256
TAG=${TAG:-models-v5}

pack() {
  mkdir -p dist
  : > "$SUMS.new"
  for v in ${VERSIONS:-v5 v1}; do
    [ -f "models/$v/metadata.json" ] || { echo "models/$v is missing"; exit 1; }
    out="dist/churn-model-$v.tar.gz"
    # Fixed owner, order and times so the same bundle gives the same archive.
    COPYFILE_DISABLE=1 tar --uid 0 --gid 0 --uname "" --gname "" -C models -cf - "$v" \
      | gzip -n > "$out"
    (cd dist && shasum -a 256 "$(basename "$out")") >> "$SUMS.new"
    echo "packed $out ($(du -h "$out" | cut -f1))"
  done
  mv "$SUMS.new" "$SUMS"
  echo "checksums in $SUMS (commit this file); upload dist/*.tar.gz to the release $TAG"
}

install() {
  [ -f "$SUMS" ] || { echo "$SUMS is missing"; exit 1; }
  if command -v gh >/dev/null 2>&1 && ! ls dist/churn-model-*.tar.gz >/dev/null 2>&1; then
    mkdir -p dist && gh release download "$TAG" --pattern 'churn-model-*.tar.gz' --dir dist
  fi
  ls dist/churn-model-*.tar.gz >/dev/null 2>&1 || {
    echo "No archive in dist/. Download churn-model-*.tar.gz from the GitHub release $TAG"
    echo "(repository page > Releases) into dist/, then run this again."
    exit 1
  }
  (cd dist && shasum -a 256 -c "../$SUMS" --ignore-missing) || { echo "checksum mismatch"; exit 1; }
  for f in dist/churn-model-*.tar.gz; do
    v=$(basename "$f" .tar.gz); v=${v#churn-model-}
    grep -q " churn-model-$v.tar.gz$" "$SUMS" || { echo "skip $f: not in $SUMS"; continue; }
    if [ -e "models/$v" ]; then echo "models/$v exists, left as it is"; continue; fi
    tar -xzf "$f" -C models && echo "installed models/$v"
  done
}

case "${1:-}" in
  pack) pack ;;
  install) install ;;
  *) sed -n '2,11p' "$0"; exit 1 ;;
esac

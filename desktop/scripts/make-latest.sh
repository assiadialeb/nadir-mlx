#!/bin/bash
# Make a release the latest one: the installed apps read their update there.
# Only once all its files are attached: before that, their check would fail.
#   make-latest.sh v0.6.0
set -euo pipefail

tag="${1:-}"
if [ $# -ne 1 ] || [[ "$tag" != v* ]]; then
  echo "Usage: make-latest.sh <tag>, for example v0.6.0" >&2
  exit 2
fi

if [ "$(gh release view "$tag" --json isPrerelease --jq .isPrerelease)" != false ]; then
  echo "$tag is a pre-release: the installed apps are not offered this version."
  exit 0
fi

file="Nadir-MLX-${tag#v}.dmg"
needed=("$file" "$file.sha256")
if [ -f "$(dirname "$0")/../update-public-key.txt" ]; then needed+=(appcast.xml); fi
attached="$(gh release view "$tag" --json assets --jq '.assets[].name')"
for name in "${needed[@]}"; do
  if ! grep -qxF "$name" <<< "$attached"; then
    echo "$name is not attached to $tag: the former release stays the latest." >&2
    exit 1
  fi
done

latest="$(gh release list --json tagName,isLatest --jq '.[] | select(.isLatest) | .tagName')"
if [ "$(printf '%s\n' "$latest" "$tag" | sort -V | tail -n 1)" != "$tag" ]; then
  echo "$latest is newer than $tag, and stays the latest."
  exit 0
fi

gh release edit "$tag" --latest
echo "$tag is the latest release: the installed apps can now find it."

#!/bin/bash
# Build the .dmg of a published release on this Mac and attach it to that release.
# For when GitHub has no Mac runner: see "Release" in desktop/README.md.
#   publish-dmg.sh v0.5.0            the release must exist on GitHub
#   publish-dmg.sh --dry-run v0.5.0  does everything except attaching the file
set -euo pipefail

dry_run=no
if [ "${1:-}" = "--dry-run" ]; then dry_run=yes; shift; fi
tag="${1:-}"
if [ $# -ne 1 ] || [[ "$tag" != v* ]]; then
  echo "Usage: publish-dmg.sh [--dry-run] <tag>, for example v0.5.0" >&2
  exit 2
fi
file="Nadir-MLX-${tag#v}.dmg"

cd "$(dirname "$0")/../.."

if [ "$dry_run" = no ]; then
  files="$(gh release view "$tag" --json assets --jq '.assets[].name')"
  if grep -qxF "$file" <<< "$files"; then
    echo "The release $tag already has $file. Delete it on GitHub to replace it." >&2
    exit 1
  fi
fi

# The code of the tag on GitHub, in its own folder: never the files being edited here.
git fetch --quiet --no-tags origin "refs/tags/$tag"
commit="$(git rev-parse 'FETCH_HEAD^{commit}')"
work="$(mktemp -d)"
trap 'git worktree remove --force "$work/nadir" 2>/dev/null || true; rm -rf "$work"' EXIT
git worktree add --quiet --detach "$work/nadir" "$commit"

swift test --package-path "$work/nadir/desktop"
"$work/nadir/desktop/scripts/make-dmg.sh" "$tag"

build="$work/nadir/desktop/build"
(cd "$build" && shasum -a 256 -c "$file.sha256")

if [ "$dry_run" = yes ]; then
  mkdir -p desktop/build
  mv "$build/$file" "$build/$file.sha256" desktop/build/
  echo "Not attached (--dry-run): $PWD/desktop/build/$file"
  exit 0
fi

gh release upload "$tag" "$build/$file" "$build/$file.sha256"

# Same sentence as the "Mac app" workflow.
notes="$(gh release view "$tag" --json body --jq .body)"
if ! grep -q "not signed by Apple" <<< "$notes"; then
  printf '%s\n\n%s\n' "$notes" "The Mac app is not signed by Apple yet: macOS asks for a confirmation the first time. See https://assiadialeb.github.io/nadir-mlx/installation.html" |
    gh release edit "$tag" --notes-file -
fi
echo "Attached $file to the release $tag."

# After the notes: the update shows them.
if [ -f "$work/nadir/desktop/update-public-key.txt" ]; then
  gh release view "$tag" --json body --jq .body > "$work/notes.md"
  "$work/nadir/desktop/scripts/appcast.py" "$tag" "$build/$file" --notes "$work/notes.md" --output "$work/appcast.xml"
  gh release upload "$tag" "$work/appcast.xml"
fi

# Last: until then, the installed apps read the file of the former release.
desktop/scripts/make-latest.sh "$tag"

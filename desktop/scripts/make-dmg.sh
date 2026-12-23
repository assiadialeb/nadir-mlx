#!/bin/bash
# Build desktop/build/Nadir-MLX-<version>.dmg and its SHA-256, from the standalone app.
#   make-dmg.sh 0.5.0    a tag such as v0.5.0 works too
set -euo pipefail

version="${1:-}"
version="${version#v}"
if ! [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.]+)?$ ]]; then
  echo "Usage: make-dmg.sh <version>, for example 0.5.0" >&2
  exit 2
fi

desktop="$(cd "$(dirname "$0")/.." && pwd)"
build="$desktop/build"
name="Nadir-MLX-$version.dmg"

NADIR_VERSION="$version" "$desktop/scripts/build.sh" --standalone
codesign --verify --deep --strict "$build/Nadir-MLX.app"

content="$build/dmg"
rm -rf "$content" "${build:?}/$name"
mkdir "$content"
cp -Rc "$build/Nadir-MLX.app" "$content/"
ln -s /Applications "$content/Applications"

# hdiutil sometimes answers "Resource busy" while macOS looks at the new files.
for attempt in 1 2 3; do
  if hdiutil create -quiet -volname "Nadir-MLX" -srcfolder "$content" -fs APFS -format ULMO "$build/$name"; then break; fi
  if [ "$attempt" = 3 ]; then echo "The disk image could not be made." >&2; exit 1; fi
  sleep 5
done
rm -rf "$content"

(cd "$build" && shasum -a 256 "$name" > "$name.sha256")

# GitHub refuses a release file of 2 GB or more.
size="$(stat -f %z "$build/$name")"
if [ "$size" -ge $((2 * 1024 * 1024 * 1024)) ]; then
  echo "$name is too large for a GitHub release." >&2
  exit 1
fi
echo "Built $build/$name ($((size / 1000000)) MB)"

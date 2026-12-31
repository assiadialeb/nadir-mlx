#!/bin/bash
# Build desktop/build/Nadir-MLX.app. Needs the Xcode command line tools, not Xcode.
#   build.sh               an app around this checkout and its venv
#   build.sh --standalone  an app that contains Python and Nadir
# NADIR_VERSION gives the version shown by macOS; make-dmg.sh sets it.
set -euo pipefail

desktop="$(cd "$(dirname "$0")/.." && pwd)"
checkout="$(dirname "$desktop")"
app="$desktop/build/Nadir-MLX.app"
resources="$app/Contents/Resources"
logo="$checkout/orchestrator/static/orchestrator/icons/nadir-mlx-logo.png"

case "${1:-}" in
  "") standalone=no ;;
  --standalone) standalone=yes ;;
  *) echo "Usage: build.sh [--standalone]" >&2; exit 2 ;;
esac

swift build --package-path "$desktop" -c release --product Nadir
products="$(swift build --package-path "$desktop" -c release --show-bin-path)"
if [ "$standalone" = yes ]; then "$desktop/scripts/build-runtime.sh"; fi

# Nadir.app is the former name: two copies with the same identifier confuse macOS.
rm -rf "$app" "$desktop/build/Nadir.app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Frameworks" "$resources"
cp "$products/Nadir" "$app/Contents/MacOS/Nadir-MLX"
cp -Rc "$products/Sparkle.framework" "$app/Contents/Frameworks/"
cp "$desktop/.build/artifacts/sparkle/Sparkle/LICENSE" "$resources/Sparkle-LICENSE.txt"
sips -z 36 36 "$logo" --out "$resources/MenuIcon.png" >/dev/null

iconset="$desktop/build/Nadir.iconset"
swift "$desktop/scripts/make-icon.swift" "$logo" "$iconset"
iconutil -c icns "$iconset" -o "$resources/Nadir.icns"

cp "$desktop/Info.plist" "$app/Contents/Info.plist"
if [ -n "${NADIR_VERSION:-}" ]; then
  plutil -replace CFBundleShortVersionString -string "$NADIR_VERSION" "$app/Contents/Info.plist"
  # Any pre-release of 0.5.0 gives 0.5.0b1, that macOS and the updates place before 0.5.0.
  plutil -replace CFBundleVersion -string "${NADIR_VERSION/-*/b1}" "$app/Contents/Info.plist"
fi
if [ "$standalone" = yes ]; then
  # Without a public key, the app has no updates: see "Updates" in README.md.
  if [ -f "$desktop/update-public-key.txt" ]; then
    plutil -insert SUPublicEDKey -string "$(cat "$desktop/update-public-key.txt")" "$app/Contents/Info.plist"
    plutil -insert SUFeedURL -string "https://github.com/assiadialeb/nadir-mlx/releases/latest/download/appcast.xml" "$app/Contents/Info.plist"
  fi
  # MLX is made for macOS 15 and later: see build-runtime.sh.
  plutil -replace LSMinimumSystemVersion -string "15.0" "$app/Contents/Info.plist"
  # -c: clones on APFS, so the copy takes no time and no space.
  cp -Rc "$desktop/build/runtime/python" "$resources/python"
  mkdir "$resources/nadir"
  # Tracked files only: never a database, a .env or a model of this checkout.
  (cd "$checkout" && git ls-files -z -- manage.py LICENSE mlx_orchestrator orchestrator ':!orchestrator/tests' ':!orchestrator/tests.py' |
    xargs -0 tar -cf - --) | tar -xf - -C "$resources/nadir"
else
  # The checkout that built the app is the folder it uses.
  plutil -insert NadirDefaultFolder -string "$checkout" "$app/Contents/Info.plist"
fi

codesign --force --sign - "$app"
echo "Built $app ($(du -sh "$app" | cut -f1 | tr -d ' '))"

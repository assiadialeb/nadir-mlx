#!/bin/bash
# Build desktop/build/Nadir-MLX.app. Needs the Xcode command line tools, not Xcode.
set -euo pipefail

desktop="$(cd "$(dirname "$0")/.." && pwd)"
checkout="$(dirname "$desktop")"
app="$desktop/build/Nadir-MLX.app"
logo="$checkout/orchestrator/static/orchestrator/icons/nadir-mlx-logo.png"

swift build --package-path "$desktop" -c release --product Nadir
binary="$(swift build --package-path "$desktop" -c release --show-bin-path)/Nadir"

# Nadir.app is the former name: two copies with the same identifier confuse macOS.
rm -rf "$app" "$desktop/build/Nadir.app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp "$binary" "$app/Contents/MacOS/Nadir-MLX"
sips -z 36 36 "$logo" --out "$app/Contents/Resources/MenuIcon.png" >/dev/null

iconset="$desktop/build/Nadir.iconset"
swift "$desktop/scripts/make-icon.swift" "$logo" "$iconset"
iconutil -c icns "$iconset" -o "$app/Contents/Resources/Nadir.icns"

cp "$desktop/Info.plist" "$app/Contents/Info.plist"
# The checkout that built the app is the folder it uses until another one is chosen.
plutil -insert NadirDefaultFolder -string "$checkout" "$app/Contents/Info.plist"

codesign --force --sign - "$app"
echo "Built $app"

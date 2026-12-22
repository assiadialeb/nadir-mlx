#!/bin/bash
# Build the stylesheet of the web interface from the classes used in the templates.
# Run it after adding a class to a template or changing theme/, then commit the result.
set -euo pipefail

version="3.4.17"
cd "$(dirname "$0")/.."

case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) platform="macos-arm64" sum="a1d0c7985759accca0bf12e51ac1dcbf0f6cf2fffb62e6e0f62d091c477a10a3" ;;
    Linux-x86_64) platform="linux-x64" sum="7d24f7fa191d2193b78cd5f5a42a6093e14409521908529f42d80b11fde1f1d4" ;;
    *) echo "No Tailwind build is declared for this system." >&2; exit 1 ;;
esac

tailwind="${XDG_CACHE_HOME:-$HOME/.cache}/nadir-mlx/tailwindcss-$version-$platform"
if [ ! -f "$tailwind" ]; then
    mkdir -p "$(dirname "$tailwind")"
    curl -fsSL -o "$tailwind.download" \
        "https://github.com/tailwindlabs/tailwindcss/releases/download/v$version/tailwindcss-$platform"
    mv "$tailwind.download" "$tailwind"
fi
if ! echo "$sum  $tailwind" | shasum -a 256 -c - >/dev/null; then
    echo "$tailwind is not the expected file. Delete it and try again." >&2
    exit 1
fi
chmod +x "$tailwind"

output="orchestrator/static/orchestrator/css/nadir.min.css"
"$tailwind" --config theme/tailwind.config.js --input theme/nadir.css --output "$output" --minify
# Lets the tests see that theme/ changed without a new build.
printf '\n/* theme %s */\n' "$(cat theme/tailwind.config.js theme/nadir.css | shasum -a 256 | cut -d' ' -f1)" >> "$output"
echo "Built $output"

#!/bin/bash
# Build desktop/build/runtime/python: a relocatable Python with Nadir's packages.
# Apple Silicon only. Downloads about 700 MB the first time; done again only when
# the requirements or this script change.
set -euo pipefail

desktop="$(cd "$(dirname "$0")/.." && pwd)"
checkout="$(dirname "$desktop")"
runtime="$desktop/build/runtime"

release="20261215"
archive="cpython-3.12.16+${release}-aarch64-apple-darwin-install_only_stripped.tar.gz"
sha256="608715a9847420a9928bdf8d2fb8138b85fdd688880a5f957c25513160597255"
url="https://github.com/astral-sh/python-build-standalone/releases/download/${release}/${archive/+/%2B}"

# Oldest macOS the app runs on. MLX and OpenCV publish nothing for an older one.
# Keep in line with build.sh.
macos="15"

if [ "$(uname -m)" != "arm64" ]; then
  echo "The standalone app can only be built on Apple Silicon." >&2
  exit 1
fi

stamp="$(cat "$checkout/requirements.txt" "$checkout/no-deps/requirements.txt" "$checkout/requirements-image.txt" "$desktop/scripts/check-runtime.py" "$0" | shasum -a 256 | cut -d' ' -f1)"
if [ "$(cat "$runtime/stamp" 2>/dev/null || true)" = "$stamp" ]; then
  echo "Python and its packages are up to date."
  exit 0
fi

rm -rf "$runtime"
mkdir -p "$runtime"
curl -sSfL -o "$runtime/python.tar.gz" "$url"
echo "$sha256  $runtime/python.tar.gz" | shasum -a 256 -c - >/dev/null
tar -xzf "$runtime/python.tar.gz" -C "$runtime"
rm "$runtime/python.tar.gz"

python="$runtime/python/bin/python3"
install=("$python" -I -m pip install --no-compile --disable-pip-version-check --progress-bar off --quiet)
"${install[@]}" -r "$checkout/requirements.txt"
"${install[@]}" --no-deps -r "$checkout/no-deps/requirements.txt"
# mflux declares older versions of MLX than Nadir uses: see requirements-image.txt.
"${install[@]}" --no-deps -r "$checkout/requirements-image.txt"

# pip took the packages made for the macOS of this Mac: replace those that have an older one.
packages="$runtime/python/lib/python3.12/site-packages"
install_for() { # <macOS version> <folder> <pattern of package names>
  local pins
  pins="$(grep -E "^($3)==" "$checkout/requirements.txt")"
  # shellcheck disable=SC2086  # One argument per package.
  "${install[@]}" --no-deps --upgrade --target "$2" --platform "macosx_$1_0_arm64" \
    --python-version 3.12 --only-binary :all: $pins
}
install_for "$macos" "$packages" "mlx|mlx-metal|opencv-python"
# A second MLX, for macOS 26 and later: on an M5 it reads a prompt about four times faster.
# The app puts it first when the Mac can use it: see NadirFolder.swift.
install_for 26 "$runtime/python/mlx-macos26" "mlx|mlx-metal"
rm -rf "$runtime/python/mlx-macos26/bin" "$runtime/python/mlx-macos26/mlx/include"

# What a running Nadir never uses: pip, the commands of the packages (they hold the path of
# this Mac), C headers, tests, and the graphical toolkit.
lib="$runtime/python/lib"
"$python" -I -m pip uninstall --yes --quiet pip
find "$runtime/python/bin" -mindepth 1 ! -name 'python3' ! -name 'python3.12' -delete
rm -rf "$runtime/python/include" "$runtime/python/share" "$lib"/pkgconfig "$lib"/tcl* "$lib"/tk* "$lib"/itcl* \
  "$lib"/thread* "$lib"/libtcl* "$lib"/libtk* "$lib/python3.12"/{idlelib,tkinter,turtledemo,ensurepip,test} \
  "$lib"/python3.12/lib-dynload/_tkinter* "$packages/torch/include" "$packages/torch/bin"/protoc* "$packages/pyarrow/include"
find "$packages" -type d \( -name tests -o -name test \) -prune -exec rm -rf {} +
find "$packages" -name '*.pyi' -delete

PYTHONDONTWRITEBYTECODE=1 "$python" -s "$desktop/scripts/check-runtime.py" "$macos"

# Python makes this cache again, in ~/Library/Caches: see NadirFolder.swift.
find "$runtime/python" -type d -name __pycache__ -prune -exec rm -rf {} +

echo "$stamp" > "$runtime/stamp"
echo "Built $runtime ($(du -sh "$runtime" | cut -f1 | tr -d ' '))"

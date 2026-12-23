#!/bin/bash
# Once: create the key that signs the updates of the Mac app. See "Updates" in desktop/README.md.
#   - the private key goes to the Keychain of this Mac, and to the GitHub secret NADIR_UPDATE_KEY
#   - the public key goes to desktop/update-public-key.txt, to commit
# Run again, it uses the same key: to set the GitHub secret again, for example.
set -euo pipefail

desktop="$(cd "$(dirname "$0")/.." && pwd)"
public_file="$desktop/update-public-key.txt"
keys=("$desktop/.build/artifacts/sparkle/Sparkle/bin/generate_keys" --account nadir-mlx)

cd "$desktop"
[ -x "${keys[0]}" ] || swift package resolve
gh auth status >/dev/null || { echo "Sign in first: gh auth login" >&2; exit 1; }

if ! public="$("${keys[@]}" -p 2>/dev/null)"; then
  if [ -f "$public_file" ]; then
    echo "The key of the installed apps is not in this Keychain, and a new one could not update them." >&2
    echo "Import your copy: ${keys[*]} -f <file>" >&2
    exit 1
  fi
  "${keys[@]}" >/dev/null
  public="$("${keys[@]}" -p)"
fi
if [ -f "$public_file" ] && [ "$(cat "$public_file")" != "$public" ]; then
  echo "The key of this Keychain is not the one of the installed apps ($public_file)." >&2
  exit 1
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
"${keys[@]}" -x "$work/private" >/dev/null
gh secret set NADIR_UPDATE_KEY < "$work/private"
echo "$public" > "$public_file"

echo "Done. Now:"
echo "1. Keep a copy of the private key in your password manager: Keychain Access, account \"nadir-mlx\"."
echo "   Without it, the installed apps can no longer be updated."
echo "2. Commit $public_file"

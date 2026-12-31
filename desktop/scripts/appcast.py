#!/usr/bin/env python3
"""Write appcast.xml: what the installed apps read to find and check an update.

    appcast.py v0.6.0 Nadir-MLX-0.6.0.dmg --notes notes.md --output appcast.xml

The .dmg is signed with the update key: from NADIR_UPDATE_KEY when it is set (GitHub),
else from the Keychain of this Mac. See "Updates" in desktop/README.md.
"""

from __future__ import annotations

import argparse
import base64
import os
import re
import subprocess
import sys
import tempfile
from email.utils import formatdate
from pathlib import Path
from xml.etree import ElementTree

DESKTOP = Path(__file__).resolve().parent.parent
PUBLIC_KEY = DESKTOP / "update-public-key.txt"
SPARKLE_TOOLS = DESKTOP / ".build/artifacts/sparkle/Sparkle/bin"
KEYCHAIN = ("--account", "nadir-mlx")  # Same account as create-update-key.sh.
RELEASES = "https://github.com/assiadialeb/nadir-mlx/releases"
SPARKLE = "http://www.andymatuschak.org/xml-namespaces/sparkle"
MINIMUM_MACOS = "15.0"
# What comes before the 32 bytes of an Ed25519 private key in a PKCS#8 file.
PKCS8_PREFIX = bytes.fromhex("302e020100300506032b657004220420")


class AppcastError(Exception):
    """The update cannot be described or signed."""


def _run(*command: str | Path) -> bytes:
    result = subprocess.run([str(part) for part in command], capture_output=True, check=False)
    if result.returncode != 0:
        raise AppcastError(f"{Path(command[0]).name}: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout


def _sign_with_key(dmg: Path, key: str, openssl: str) -> tuple[str, str]:
    """Return the public key and the signature, from a key exported by Sparkle."""
    try:
        seed = base64.b64decode(key.strip(), validate=True)
    except ValueError as exc:
        raise AppcastError("The update key is not valid base64.") from exc
    if len(seed) != 32:
        raise AppcastError("The update key must hold 32 bytes: export it with generate_keys -x.")
    with tempfile.TemporaryDirectory() as folder:  # Only this user can open it.
        private = Path(folder) / "key.der"
        private.write_bytes(PKCS8_PREFIX + seed)
        key_file = ("-inkey", private, "-keyform", "DER")
        public = _run(openssl, "pkey", "-in", private, "-inform", "DER", "-pubout", "-outform", "DER")
        signature = _run(openssl, "pkeyutl", "-sign", *key_file, "-rawin", "-in", dmg)
    return base64.b64encode(public[-32:]).decode(), base64.b64encode(signature).decode()


def _sign_with_keychain(dmg: Path) -> tuple[str, str]:
    if not (SPARKLE_TOOLS / "sign_update").is_file():
        raise AppcastError("Sparkle is missing: run swift build --package-path desktop first.")
    public = _run(SPARKLE_TOOLS / "generate_keys", *KEYCHAIN, "-p").decode().strip()
    return public, _run(SPARKLE_TOOLS / "sign_update", *KEYCHAIN, "-p", dmg).decode().strip()


def sign(dmg: Path, *, key: str = "", openssl: str = "openssl") -> str:
    """Sign with the key that the installed apps expect. Any other one is refused."""
    public, signature = _sign_with_key(dmg, key, openssl) if key.strip() else _sign_with_keychain(dmg)
    if public != PUBLIC_KEY.read_text().strip():
        raise AppcastError(f"This is not the key of {PUBLIC_KEY.name}: the installed apps would refuse the update.")
    return signature


def appcast(tag: str, dmg: Path, signature: str, notes: str) -> bytes:
    version = tag.removeprefix("v")
    if not re.fullmatch(r"\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?", version):
        raise AppcastError(f"{tag} is not a version, for example v0.6.0.")
    ElementTree.register_namespace("sparkle", SPARKLE)
    root = ElementTree.Element("rss", version="2.0")
    channel = ElementTree.SubElement(root, "channel")
    ElementTree.SubElement(channel, "title").text = "Nadir-MLX"
    item = ElementTree.SubElement(channel, "item")

    def add(name: str, text: str, **attributes: str) -> None:
        ElementTree.SubElement(item, name, attributes).text = text

    add("title", version)
    add("pubDate", formatdate())
    # Same rule as CFBundleVersion in build.sh.
    add(f"{{{SPARKLE}}}version", re.sub("-.*", "b1", version))
    add(f"{{{SPARKLE}}}shortVersionString", version)
    add(f"{{{SPARKLE}}}minimumSystemVersion", MINIMUM_MACOS)
    add(f"{{{SPARKLE}}}fullReleaseNotesLink", RELEASES)
    add("description", notes.replace("\r\n", "\n"), **{f"{{{SPARKLE}}}format": "markdown"})
    ElementTree.SubElement(item, "enclosure", {
        "url": f"{RELEASES}/download/{tag}/{dmg.name}",
        "length": str(dmg.stat().st_size),
        "type": "application/octet-stream",
        f"{{{SPARKLE}}}edSignature": signature,
    })
    return ElementTree.tostring(root, encoding="utf-8", xml_declaration=True)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the appcast.xml of a release.")
    parser.add_argument("tag")
    parser.add_argument("dmg", type=Path)
    parser.add_argument("--notes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args(arguments)
    try:
        signature = sign(options.dmg, key=os.environ.get("NADIR_UPDATE_KEY", ""))
        options.output.write_bytes(appcast(options.tag, options.dmg, signature, options.notes.read_text()))
    except (AppcastError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"Wrote {options.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

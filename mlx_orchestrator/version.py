"""The version of Nadir, for the pages and the backups."""

from __future__ import annotations

import plistlib
import subprocess
from functools import cache

from mlx_orchestrator.paths import CODE_DIR


@cache
def nadir_version() -> str:
    """The one of the Mac app, or of the checkout. Empty when nothing says it."""
    # In the app, the code is in Contents/Resources/nadir.
    if CODE_DIR.parent.name == "Resources":
        try:
            return str(plistlib.loads((CODE_DIR.parents[1] / "Info.plist").read_bytes())["CFBundleShortVersionString"])
        except (OSError, ValueError, KeyError):
            return ""
    try:
        found = subprocess.run(
            ["git", "-C", str(CODE_DIR), "describe", "--tags"], capture_output=True, text=True, check=False, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return found.stdout.strip().removeprefix("v")

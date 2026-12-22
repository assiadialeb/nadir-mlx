"""Where Nadir's code is, and where it writes.

Both are the same folder in a checkout. The Mac app sets ``NADIR_HOME``: its code is
inside the signed app, which must stay unchanged and is replaced by each update.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path

HOME_ENV = "NADIR_HOME"
CODE_DIR = Path(__file__).resolve().parent.parent


def nadir_home(environ: Mapping[str, str] | None = None) -> Path:
    """Folder of ``.env``, the database, ``data``, the logs and the static files."""
    custom = (os.environ if environ is None else environ).get(HOME_ENV, "").strip()
    if not custom:
        return CODE_DIR
    home = Path(custom).expanduser()
    if not home.is_absolute():
        raise ValueError(f"{HOME_ENV} must be an absolute path, not {custom!r}.")
    return home


def python_executable(code_dir: Path = CODE_DIR) -> str:
    """Python of the model servers: the ``venv`` of the checkout, or the current one."""
    venv_python = code_dir / "venv" / "bin" / "python"
    return str(venv_python) if venv_python.exists() else sys.executable

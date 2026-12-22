"""State kept once per process, held in an object instead of rebound globals."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field


@dataclass
class OncePerProcess:
    """A step to do at most once per process.

    When threads can compete, hold ``lock`` to read and set ``done``.
    """

    done: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)

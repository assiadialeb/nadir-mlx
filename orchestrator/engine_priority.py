"""Give a model server the macOS priority of an app somebody is waiting for.

Each token needs the processor before the GPU can work. macOS holds a program without a window to
the ordinary priority, so other work on the Mac (a build, a scan) makes every token wait.
"""

from __future__ import annotations

import ctypes
import sys
import threading

# <sys/resource.h>: the role of a process.
_PRIO_DARWIN_ROLE = 6
_ROLE_UI = 2
# <sys/qos.h>: the class of a thread. It only counts once the process has the role above.
_USER_INTERACTIVE = 0x21


def answer_before_background_work() -> None:
    """Raise this process, its current thread and the Python threads it starts next.

    Needs no special right. If macOS refuses, the server runs as before.
    """
    if sys.platform != "darwin":
        return
    system = ctypes.CDLL(None)
    if system.setpriority(_PRIO_DARWIN_ROLE, 0, _ROLE_UI) != 0:
        return

    def raise_thread() -> None:
        system.pthread_set_qos_class_self_np(ctypes.c_uint(_USER_INTERACTIVE), 0)

    raise_thread()
    run = threading.Thread.run

    def run_raised(thread: threading.Thread) -> None:
        raise_thread()
        run(thread)

    threading.Thread.run = run_raised  # type: ignore[method-assign]

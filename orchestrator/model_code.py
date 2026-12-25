"""A model never runs the Python code of its folder without the permission of the user (MLX-247).

The engines refuse it by default, but some of their models ask ``transformers`` for it without the user. All of them
pass through the same function there.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NoReturn

ALLOWED = "--trust-remote-code"
REFUSAL = "This model needs to run its own code, and you did not allow it."


def refuse_model_code(argv: Sequence[str]) -> None:
    """At the start of each engine, before it loads a model."""
    if ALLOWED in argv:
        return
    from transformers import dynamic_module_utils

    dynamic_module_utils.get_class_in_module = _refuse


def _refuse(*_given: Any, **_options: Any) -> NoReturn:
    raise ValueError(REFUSAL)

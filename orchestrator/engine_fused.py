"""Compute parts of a model in few GPU programs, where mlx-vlm launches many small ones.

The numbers are the same up to the rounding of 16-bit values. When something does not fit (a format,
a size, another mlx-vlm), the computation of mlx-vlm stays.
"""

from __future__ import annotations

import importlib
import inspect
import logging
from typing import Any

logger = logging.getLogger(__name__)

_QWEN4 = "mlx_vlm.models.qwen4_exp.language"
_CONNECTIONS = "orchestrator.fused_connections"


def install_in_mlx_vlm(model_type: str | None) -> None:
    """Only for the family that was measured. The others keep their own path."""
    if model_type != "qwen4_exp":
        return
    try:
        _fuse_hyper_connections(importlib.import_module(_QWEN4), importlib.import_module(_CONNECTIONS).fused)
    except (ImportError, AttributeError):
        logger.warning("Qwen3.8 answers at its ordinary speed: this mlx-vlm works in another way.")


def _fuse_hyper_connections(qwen4: Any, fused: Any) -> None:
    """In the ordinary path, and in the one that checks the tokens of fast generation (MTP)."""
    residual, invariant = qwen4.Qwen4ExpGatedResidual, qwen4.Qwen4ExpBatchInvariantForward
    alone, checked = residual.__call__, invariant._hyper_connection
    for method, parameters in ((alone, ["self", "hyper_input"]), (checked, ["self", "module", "hidden_states"])):
        if [*inspect.signature(method).parameters] != parameters:
            raise AttributeError(method.__qualname__)

    def _call(self: Any, hyper_input: Any) -> Any:
        done = fused(self, hyper_input)
        return alone(self, hyper_input) if done is None else done

    def _hyper_connection(self: Any, module: Any, hidden_states: Any) -> Any:
        done = fused(module, hidden_states)
        return checked(self, module, hidden_states) if done is None else done

    residual.__call__, invariant._hyper_connection = _call, _hyper_connection

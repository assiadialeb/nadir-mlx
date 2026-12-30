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
# All of them run this code: qwen4_exp (Qwen3.8), qwen4_moe (Qwen4-35B-A3B), qwen4, and the same without images.
_QWEN4_TYPES = "qwen4"
_CONNECTIONS = "orchestrator.fused_connections"
_EXPERTS = "orchestrator.fused_experts"
_VERIFIER = "mlx_vlm.models.qwen3_5.speculative_verifier"


def install_in_mlx_lm() -> None:
    _install_experts("mlx_lm.models.switch_layers")


def install_in_mlx_vlm(model_type: str | None) -> None:
    """The experts for each family that has some, the hyper-connections for the models of Qwen4."""
    _install_experts("mlx_vlm.models.switch_layers", _VERIFIER)
    if not (model_type or "").startswith(_QWEN4_TYPES):
        return
    try:
        _fuse_hyper_connections(importlib.import_module(_QWEN4), importlib.import_module(_CONNECTIONS).fused)
    except (ImportError, AttributeError):
        logger.warning("Qwen4 models answer at their ordinary speed: this mlx-vlm works in another way.")


def _install_experts(layers: str, verifier: str | None = None) -> None:
    try:
        fused = importlib.import_module(_EXPERTS).fused
        block = importlib.import_module(layers).SwitchGLU
        if verifier is not None:
            _fuse_checked_experts(importlib.import_module(verifier).Qwen3_5BatchInvariantForward, fused)
        _fuse_experts(block, fused)
    except (ImportError, AttributeError):
        logger.warning("Models with experts answer at their ordinary speed: this engine works in another way.")


def _fuse_experts(block: Any, fused: Any) -> None:
    ordinary = block.__call__
    parameters = [*inspect.signature(ordinary).parameters]
    if parameters not in (["self", "x", "indices"], ["self", "x", "indices", "weights", "shared", "residual"]):
        raise AttributeError(ordinary.__qualname__)

    def _call(self: Any, x: Any, indices: Any, *more: Any, **named: Any) -> Any:
        done = fused(self, x, indices)
        if done is None:
            return ordinary(self, x, indices, *more, **named)
        return _combined(self, done, *more, **named) if more or named else done

    block.__call__ = _call


def _combined(block: Any, done: Any, weights: Any = None, shared: Any = None, residual: Any = None) -> Any:
    return block._combine(done, weights, shared, residual)


def _fuse_checked_experts(invariant: Any, fused: Any) -> None:
    """Qwen checks the tokens of fast generation (MTP) without the call of the block."""
    ordinary = invariant._switch_glu
    if [*inspect.signature(ordinary).parameters] != ["self", "switch_mlp", "x", "indices"]:
        raise AttributeError(ordinary.__qualname__)

    def _switch_glu(self: Any, switch_mlp: Any, x: Any, indices: Any) -> Any:
        done = fused(switch_mlp, x, indices)
        return ordinary(self, switch_mlp, x, indices) if done is None else done

    invariant._switch_glu = _switch_glu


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

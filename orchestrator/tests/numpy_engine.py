"""mlx without a GPU: numpy holds the numbers, and each GPU program answers zeros of the sizes that it announced.

It shows how the programs are chosen and launched on a computer without Metal. The numbers themselves are compared on
a Mac, by the tests marked ``needs_gpu``.
"""

from __future__ import annotations

import types
from typing import Any

import numpy as np


class Layer(dict):
    """Like ``mlx.nn.Module``: the parts are keys and attributes."""

    training = False

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def parameters(self) -> dict[str, Any]:
        return dict(self)

    def __call__(self, x: Any, *_experts: Any, **_named: Any) -> Any:
        return np.zeros((*x.shape[:-1], self["outputs"]), dtype=x.dtype)


class Linear(Layer):
    def __init__(self, inputs: int, outputs: int, **more: Any) -> None:
        super().__init__({"weight": np.zeros((outputs, inputs), dtype=np.float16), "outputs": outputs} | more)


class QuantizedLinear(Layer):
    def __init__(self, inputs: int, outputs: int, *experts: int, **more: Any) -> None:
        sizes = (*experts, outputs, inputs // 64)
        super().__init__({
            "weight": np.zeros((*experts, outputs, inputs // 8), dtype=np.uint32), "scales": np.zeros(sizes, dtype=np.float16),
            "biases": np.zeros(sizes, dtype=np.float16), "bits": 4, "group_size": 64, "mode": "affine", "outputs": outputs,
        } | more)


class QuantizedEmbedding(QuantizedLinear):
    pass


class Mlx:
    """What the modules call ``mx``. `launched` names the programs, `refuses` makes Metal refuse them."""

    bfloat16 = np.float16
    Dtype, array = type, staticmethod(np.array)
    gpu = "gpu"

    def __init__(self) -> None:
        self.launched: list[str] = []
        self.refuses = False
        self.fast = types.SimpleNamespace(metal_kernel=self._program)
        self.metal = types.SimpleNamespace(is_available=lambda: True)

    def __getattr__(self, name: str) -> Any:
        return getattr(np, name)

    def _program(self, name: str, input_names: list[str], output_names: list[str], **_source: Any) -> Any:
        def launch(inputs: Any, grid: Any, threadgroup: Any, output_shapes: Any, output_dtypes: Any, template: Any = ()) -> Any:
            if self.refuses:
                raise RuntimeError("Metal")
            assert len(inputs) == len(input_names) and len(output_shapes) == len(output_dtypes) == len(output_names)
            assert all(whole % part == 0 for whole, part in zip(grid, threadgroup, strict=True))
            assert all(isinstance(value, (int, type, np.dtype)) for _name, value in template)
            self.launched.append(name)
            return [np.zeros(shape, dtype=dtype) for shape, dtype in zip(output_shapes, output_dtypes, strict=True)]
        return launch

    def softmax(self, x: Any, axis: int) -> Any:
        return np.exp(x) / np.exp(x).sum(axis=axis, keepdims=True)

    def sigmoid(self, x: Any) -> Any:
        return 1 / (1 + np.exp(-x))

    def put_along_axis(self, x: Any, places: Any, values: Any, axis: int) -> Any:
        np.put_along_axis(x, places, values, axis=axis)
        return x

    def dequantize(self, weight: Any, scales: Any, *_format: Any) -> Any:
        return np.zeros((*weight.shape[:-1], scales.shape[-1] * 64), dtype=np.float32)

    def contiguous(self, x: Any) -> Any:
        return x

    def default_device(self) -> str:
        return self.gpu

    def clear_cache(self) -> None:
        """numpy keeps nothing aside."""

    def set_cache_limit(self, _size: int) -> None:
        """numpy keeps nothing aside."""

    def eval(self, *_arrays: Any) -> None:
        """Nothing waits here."""

    async_eval = eval


def install(monkeypatch: Any, *modules: Any) -> Mlx:
    """Gives numpy to these modules instead of mlx, and forgets the programs that they made before."""
    mx = Mlx()
    nn = types.SimpleNamespace(Linear=Linear, QuantizedLinear=QuantizedLinear, QuantizedEmbedding=QuantizedEmbedding, Module=Layer)
    for module in modules:
        monkeypatch.setattr(module, "mx", mx)
        monkeypatch.setattr(module, "nn", nn, raising=False)
        for name, kept in (("_state", {"broken": False}), ("_proven", set())):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, kept)
        for name, made in list(vars(module).items()):
            if hasattr(made, "cache_clear"):  # Put back at the end: no program of numpy stays for the next tests.
                monkeypatch.setattr(module, name, made.__wrapped__)
    return mx

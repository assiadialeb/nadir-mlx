"""Give the engines the default settings of a server that their command line does not take (MLX-191).

An app always wins: these values are used only for what its request leaves out.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

FLAGS: dict[str, Callable[[str], float | int]] = {
    "temp": float,
    "top-p": float,
    "top-k": int,
    "repetition-penalty": float,
}


def take_flags(argv: list[str], names: tuple[str, ...]) -> dict[str, float | int]:
    """Remove these options from the command line, and return their values."""
    values: dict[str, float | int] = {}
    for name in names:
        flag = f"--{name}"
        while flag in argv:
            index = argv.index(flag)
            values[name] = FLAGS[name](argv[index + 1])
            del argv[index:index + 2]
    return values


def install_in_mlx_lm(server: Any, repetition_penalty: float | None) -> None:
    """``mlx_lm.server`` has options for the other settings, not for this one."""
    if repetition_penalty is None:
        return
    check = server.APIHandler.validate_model_parameters

    def validate_model_parameters(self: Any) -> None:
        # Called for each request, once its settings are read.
        if self.body.get("repetition_penalty") is None:
            self.repetition_penalty = repetition_penalty
        check(self)

    server.APIHandler.validate_model_parameters = validate_model_parameters


def install_in_mlx_vlm(requests: Any, defaults: dict[str, float | int]) -> None:
    """``mlx_vlm.server`` reads the settings of the author by itself, but not those of the server."""
    if not defaults:
        return
    resolve = requests.resolve_sampling_defaults
    build = requests._build_gen_args

    def resolve_sampling_defaults(
        config: Any,
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
    ) -> tuple[float, float, int]:
        return resolve(
            config,
            temperature=defaults.get("temp") if temperature is None else temperature,
            top_p=defaults.get("top-p") if top_p is None else top_p,
            top_k=defaults.get("top-k") if top_k is None else top_k,
        )

    def _build_gen_args(*args: Any, **kwargs: Any) -> Any:
        generation = build(*args, **kwargs)
        if generation.repetition_penalty is None:
            generation.repetition_penalty = defaults.get("repetition-penalty")
        return generation

    requests.resolve_sampling_defaults = resolve_sampling_defaults
    requests._build_gen_args = _build_gen_args

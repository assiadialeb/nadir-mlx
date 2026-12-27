"""The settings behind the scores of a quality test, to compare only what can be compared (MLX-191)."""

from __future__ import annotations

from typing import Any

from orchestrator.answer_defaults import CHAT_MODES, values_in_use
from orchestrator.benchmark_selectors import specialized_of
from orchestrator.models import BenchmarkRun
from orchestrator.reasoning_levels import thinks

# Sent with each question. Then the model always takes the most likely word: top_p and top_k change nothing.
TEST_TEMPERATURE = 0


def run_thinks(run: BenchmarkRun) -> bool:
    """Whether the tested name reasons: a specialized model has its own choice (MLX-266)."""
    return run.instance is not None and thinks(run.instance, specialized_of(run).get("reasoning", ""))


def settings_of_test(run: BenchmarkRun) -> dict[str, Any]:
    """What shapes the answers of this test. The settings of another program are unknown."""
    settings: dict[str, Any] = {"temperature": TEST_TEMPERATURE}
    server = run.instance
    if server and server.launch_mode in CHAT_MODES:
        used = values_in_use(server.model_name, server.server_config)
        settings["repetition_penalty"] = float(used["repetition_penalty"]["value"])
        settings["thinks"] = run_thinks(run)
    return settings


def settings_text(settings: dict[str, Any] | None) -> str:
    if not settings:
        return "Not noted: this test is older than this information"
    parts = [f"Temperature {settings['temperature']}, asked by the test"]
    if "thinks" in settings:
        parts.append(f"repetition penalty {settings['repetition_penalty']:g}")
        parts.append("with reasoning" if settings["thinks"] else "without reasoning")
    return ", ".join(parts)


def comparison_warning(first: dict[str, Any] | None, second: dict[str, Any] | None) -> str:
    """Why the scores of two tests may differ without the model being better. Empty when nothing is known."""
    if first == second:
        return ""
    if not first or not second:
        return "The settings of one of these tests are not known. The scores may differ because of them."
    return f"The settings are different. A: {settings_text(first)}. B: {settings_text(second)}."

"""MCP tool definitions for Nadir instance and gateway control."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from asgiref.sync import sync_to_async
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from orchestrator.mcp import measures, options, services, specialized
from orchestrator.models import InferenceInstance


def _json_result(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, default=str)


def _json_error(message: str) -> str:
    return _json_result({"data": None, "error": message, "meta": {}})


async def nadir_instances_list() -> str:
    """List inference instances (id, alias, status, port, launch mode)."""
    rows = await services.list_instances()
    return _json_result({"data": rows, "error": None, "meta": {"total": len(rows)}})


async def nadir_instance_get(instance_id: int) -> str:
    """Fetch one inference instance by numeric database id."""
    try:
        row = await services.get_instance(instance_id)
    except InferenceInstance.DoesNotExist:
        return _json_error(f"Instance {instance_id} not found.")
    return _json_result({"data": row, "error": None, "meta": {}})


async def nadir_instance_start(instance_id: int) -> str:
    """Start (or restart) a registered instance by id. No-op if already running."""
    try:
        result = await services.start_instance(instance_id)
    except InferenceInstance.DoesNotExist:
        return _json_error(f"Instance {instance_id} not found.")
    except (ValueError, RuntimeError) as exc:
        return _json_error(str(exc))
    return _json_result({"data": result, "error": None, "meta": {}})


async def nadir_instance_stop(instance_id: int) -> str:
    """Stop a registered instance by id. No-op if already stopped."""
    try:
        result = await services.stop_instance_async(instance_id)
    except InferenceInstance.DoesNotExist:
        return _json_error(f"Instance {instance_id} not found.")
    except RuntimeError as exc:
        return _json_error(str(exc))
    return _json_result({"data": result, "error": None, "meta": {}})


async def nadir_models_list() -> str:
    """List downloaded model folders with capability flags."""
    rows = await services.list_downloaded_models()
    return _json_result({"data": rows, "error": None, "meta": {"total": len(rows)}})


async def nadir_gateway_health() -> str:
    """Probe Nadir Gateway /health and list currently advertised model aliases."""
    result = await services.gateway_health()
    return _json_result({"data": result, "error": None if result.get("ok") else result.get("error"), "meta": {}})


async def _answer(work: Callable[..., Any], *args: Any, **kwargs: Any) -> str:
    """Run a function that uses the database, and turn a refusal into a message."""
    try:
        result = await sync_to_async(work, thread_sensitive=True)(*args, **kwargs)
    except InferenceInstance.DoesNotExist:
        return _json_error("Instance not found. nadir_instances_list gives the ids.")
    except (ValueError, RuntimeError) as exc:
        return _json_error(str(exc))
    return _json_result({"data": result, "error": None, "meta": {}})


def _with_instance(work: Callable[..., Any]) -> Callable[..., Any]:
    return lambda instance_id, *args, **kwargs: work(
        InferenceInstance.objects.get(pk=instance_id), *args, **kwargs
    )


async def nadir_options_get(instance_id: int) -> str:
    """Options of a model server: value, default, allowed values, and which ones can change."""
    return await _answer(_with_instance(options.describe_options), instance_id)


async def nadir_options_set(instance_id: int, changes: dict[str, Any], restart: bool = False) -> str:
    """Change options of a model server. Ask the user first.

    ``changes`` maps names from nadir_options_get to values; null goes back to the default.
    A refused value changes nothing. Options apply when the model loads: a running one needs
    ``restart=true``, which stops its requests in progress. It then loads in the background:
    follow it with nadir_instance_get. nadir_options_undo goes back.
    """
    return await _answer(_with_instance(options.set_options), instance_id, changes, restart=restart)


async def nadir_options_undo(instance_id: int, steps: int = 1, restart: bool = False) -> str:
    """Go back to the options before the last changes made by nadir_options_set.

    ``steps`` is the number of changes to undo. A running model needs ``restart=true``,
    which stops its requests in progress.
    """
    return await _answer(
        _with_instance(options.undo_options), instance_id, steps=steps, restart=restart
    )


async def nadir_specialized_list(instance_id: int) -> str:
    """Specialized models of a server: other names for the same loaded model, each with its own instructions.

    It gives their settings and whether they have instructions. Only the user can read the instructions, in the app.
    """
    return await _answer(_with_instance(specialized.list_specialized), instance_id)


async def nadir_specialized_set(
    instance_id: int,
    name: str,
    instructions: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    reasoning: str | None = None,
    source_language: str | None = None,
    target_language: str | None = None,
    empty: list[str] | None = None,
) -> str:
    """Create a specialized model of a Text or Multimodal server, or change it if the name exists. Ask the user first.

    ``instance_id`` comes from nadir_instances_list. ``name`` has no space: the apps use it as a model name.
    ``instructions`` is the system prompt; it replaces the former one, which cannot be read or brought back.
    ``source_language`` and ``target_language`` are codes such as en or pt-BR, for a model made to translate: it reads
    no instructions. What is not given stays as it is. ``empty`` lists what to remove, by the names above. The model does not restart.
    """
    given = {
        "instructions": instructions, "temperature": temperature, "max_tokens": max_tokens, "reasoning": reasoning,
        "source_language": source_language, "target_language": target_language,
    }
    return await _answer(
        _with_instance(specialized.set_specialized), instance_id, name, given, empty=empty
    )


async def nadir_specialized_remove(instance_id: int, name: str) -> str:
    """Remove a specialized model and its instructions. Ask the user first: they cannot be brought back.

    The model itself stays, with its other names.
    """
    return await _answer(_with_instance(specialized.remove_specialized), instance_id, name)


async def nadir_benchmark_start(
    instance_id: int, kind: str = "PERF", preset: str = "quick", specialized: str = "",
) -> str:
    """Start a benchmark of a running Text or Multimodal model, and return at once.

    ``kind``: PERF (speed), QUALITY (30 minutes or more), COMPLETE (both) or CONVERSATION
    (does the model read a long conversation again at each message?).
    The times of a specialized model that reasons include its reasoning; ``ttft_p50_ms`` is the start of the answer.
    ``preset``, for the speed: quick (1 minute), standard (5 minutes) or full (over 20 minutes).
    For a conversation: quick (8,000 tokens, 1 minute) or full (32,000 tokens, 5 minutes or more).
    ``specialized``: the name of one of its specialized models, to test it with its instructions and its reasoning.
    Follow it with nadir_benchmark_get. Other requests to the model change the result.
    """
    return await _answer(measures.start_run, instance_id, kind, preset, specialized)


async def nadir_benchmark_get(run_id: int) -> str:
    """Progress of a benchmark, and its results when its status is COMPLETED."""
    return await _answer(measures.get_run, run_id)


async def nadir_benchmarks_list(instance_id: int | None = None) -> str:
    """Most recent benchmarks, of one model server or of all."""
    return await _answer(measures.list_runs, instance_id)


async def nadir_benchmarks_compare(first_run_id: int, second_run_id: int) -> str:
    """Compare two finished benchmarks, and show the options that differ."""
    return await _answer(measures.compare_runs, first_run_id, second_run_id)


async def nadir_memory_get() -> str:
    """Memory of the Mac in GB: total, in use, to keep free, and what each model needs."""
    return await _answer(measures.memory_state)


# The assistant reads these to know when to ask the user first.
_READS = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
_ADDS = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
# Interrupts requests, or replaces something that cannot be brought back.
_CAN_DESTROY = ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=False)

_TOOLS = (
    (nadir_instances_list, _READS),
    (nadir_instance_get, _READS),
    (nadir_instance_start, _ADDS),
    (nadir_instance_stop, _CAN_DESTROY),
    (nadir_models_list, _READS),
    (nadir_gateway_health, _READS),
    (nadir_options_get, _READS),
    (nadir_options_set, _CAN_DESTROY),
    (nadir_options_undo, _CAN_DESTROY),
    (nadir_specialized_list, _READS),
    (nadir_specialized_set, _CAN_DESTROY),
    (nadir_specialized_remove, _CAN_DESTROY),
    (nadir_benchmark_start, _ADDS),
    (nadir_benchmark_get, _READS),
    (nadir_benchmarks_list, _READS),
    (nadir_benchmarks_compare, _READS),
    (nadir_memory_get, _READS),
)


def register_tools(mcp: FastMCP) -> None:
    """Register Nadir MCP tools on the given FastMCP instance."""
    for tool, hints in _TOOLS:
        mcp.tool(annotations=hints)(tool)

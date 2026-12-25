"""Ready-made settings to connect an app to a model (MLX-203).

An app is described once, in ``APPS``: the window and its tests follow. Nadir only shows
the settings: it never writes in the files of another app.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass

from django.conf import settings

from orchestrator.answer_defaults import values_in_use
from orchestrator.gateway.middleware import DOCKER_HOST
from orchestrator.lifecycle_selectors import is_on_demand_lifecycle
from orchestrator.model_utils import instance_reads_images
from orchestrator.models import InferenceInstance
from orchestrator.playground_tools import can_use_tools
from orchestrator.secret_store import GATEWAY_KEY_NAME, is_configured
from orchestrator.security_utils import is_loopback_bind_host
from orchestrator.skills import context_tokens
from orchestrator.specialized_models import find_specialized

PLACES = (
    ("mac", "On this Mac"),
    ("docker", "In Docker on this Mac"),
    ("network", "On another computer"),
    ("typed", "Through another address"),
)
KEY_PLACEHOLDER = "YOUR-NADIR-KEY"
# Some apps refuse an empty key. Nadir accepts any when it has none.
NO_KEY = "no-key"
# A coding app sends its instructions, its tools and whole files with each question.
SHORTEST_CODING_CONTEXT = 32_000
_LOCAL_HOST = "127.0.0.1"
_EVERY_ADDRESS = {"0.0.0.0", "::"}
_TYPED_ADDRESS = re.compile(
    r"(https?://(?:[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?|\[[0-9a-f:.]+\])(?::(\d{1,5}))?)((?:/[\w.~-]+)*)/*", re.IGNORECASE
)

Fields = list[tuple[str, str]]


@dataclass(frozen=True)
class Connection:
    """What an app needs to know about a model."""

    model: str
    address: str  # Without /v1.
    key: str
    longest_answer: int
    context: int | None
    has_tools: bool
    sees_images: bool

    @property
    def openai(self) -> str:
        return f"{self.address}/v1"


# --- The apps ---


def _json(value: object) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False)


def _opencode(to: Connection) -> str:
    limit = {"context": to.context, "output": to.longest_answer} if to.context else {"output": to.longest_answer}
    seen = ["text", "image"] if to.sees_images else ["text"]
    return _json({
        "$schema": "https://opencode.ai/config.json",
        "model": f"nadir/{to.model}",
        "providers": {
            "nadir": {
                "name": "Nadir",
                "package": "@opencode/ai/providers/openai-compatible",
                "settings": {"baseURL": to.openai, "apiKey": to.key},
                "models": {
                    to.model: {
                        "name": to.model,
                        "capabilities": {"tools": to.has_tools, "input": seen, "output": ["text"]},
                        "limit": limit,
                    },
                },
            },
        },
    })


def _cline(to: Connection) -> Fields:
    return [
        ("API Provider", "OpenAI Compatible"),
        ("Base URL", to.openai),
        ("OpenAI Compatible API Key", to.key),
        ("Model ID", to.model),
        ("Supports Images", "Yes" if to.sees_images else "No"),
        *([("Context Window Size", str(to.context))] if to.context else []),
        ("Max Output Tokens", str(to.longest_answer)),
    ]


def _continue(to: Connection) -> str:
    # A text between quotes is written the same way in YAML and in JSON.
    model, address, key = (json.dumps(value) for value in (to.model, to.openai, to.key))
    capabilities = [
        *(["      - tool_use"] if to.has_tools else []),
        *(["      - image_input"] if to.sees_images else []),
    ]
    return "\n".join([
        "name: Nadir",
        "version: 1.0.0",
        "schema: v1",
        "models:",
        f"  - name: {model}",
        "    provider: openai",
        f"    model: {model}",
        f"    apiBase: {address}",
        f"    apiKey: {key}",
        "    roles:",
        "      - chat",
        "      - edit",
        "      - apply",
        *(["    capabilities:", *capabilities] if capabilities else []),
        "    defaultCompletionOptions:",
        *([f"      contextLength: {to.context}"] if to.context else []),
        f"      maxTokens: {to.longest_answer}",
    ])


def _zed(to: Connection) -> str:
    # Zed has no place for the key in this file, and refuses a model without a size.
    return _json({"language_models": {"openai_compatible": {"Nadir": {
        "api_url": to.openai,
        "available_models": [{
            "name": to.model,
            "max_tokens": to.context or SHORTEST_CODING_CONTEXT,
            "max_output_tokens": to.longest_answer,
            "capabilities": {
                "tools": to.has_tools,
                "images": to.sees_images,
                "parallel_tool_calls": False,
                "prompt_cache_key": False,
                "max_tokens_parameter": True,
            },
        }],
    }}}})


def _claude_code(to: Connection) -> str:
    # Each size of Claude model leads to this one: small tasks use another size than the conversation.
    sizes = ("OPUS", "SONNET", "HAIKU", "FABLE")
    return _json({"env": {
        "ANTHROPIC_BASE_URL": to.address,
        "ANTHROPIC_AUTH_TOKEN": to.key,
        "ANTHROPIC_MODEL": to.model,
        **{f"ANTHROPIC_DEFAULT_{size}_MODEL": to.model for size in sizes},
        **({"CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(to.context)} if to.context else {}),
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(to.longest_answer),
    }})


def _open_webui(to: Connection) -> Fields:
    return [("API Base URL", to.openai), ("API Key", to.key), ("API Type", "Chat Completions"), ("Model", to.model)]


def _other(to: Connection) -> Fields:
    return [
        ("OpenAI address", to.openai),
        ("Anthropic address", to.address),
        ("Ollama address", to.address),
        ("Model", to.model),
        ("Key", to.key),
        *([("Context size (tokens)", str(to.context))] if to.context else []),
        ("Tools", "Yes" if to.has_tools else "No"),
    ]


@dataclass(frozen=True)
class App:
    """One app. ``settings`` gives a text to paste, or the fields to fill in one by one."""

    key: str
    name: str
    where: str
    settings: Callable[[Connection], str | Fields]
    is_for_code: bool = False


# Only apps that were tried for real: see docs/usage/integration-recipes.md.
APPS = (
    App(
        "opencode", "OpenCode",
        "Paste this in the file ~/.config/opencode/opencode.json of your home folder. If the file already has content, "
        "keep it and add only the “nadir” part, inside “providers”. Then start OpenCode again, and choose the model with /models.",
        _opencode, is_for_code=True,
    ),
    App(
        "cline", "Cline",
        "In VS Code, open Cline, then its Settings (the gear). Fill in these fields under API Configuration. "
        "The last ones are under Model Configuration. Then click Done.",
        _cline, is_for_code=True,
    ),
    App(
        "continue", "Continue",
        "Paste this in the file ~/.continue/config.yaml of your home folder. If the file already lists models, "
        "keep it and add only the part that starts with “- name”, under “models”.",
        _continue, is_for_code=True,
    ),
    App(
        "zed", "Zed",
        "Paste this in the file ~/.config/zed/settings.json of your home folder. If the file already has content, "
        "keep it and add only the “language_models” part. Then, in the settings of Zed, open AI, LLM Providers, "
        f"Nadir, and enter your key ({NO_KEY} if Nadir has none). It is not in the file. Choose the model at the bottom of the agent.",
        _zed, is_for_code=True,
    ),
    App(
        "claude-code", "Claude Code",
        "Paste this in the file ~/.claude/settings.json of your home folder. Claude Code then uses this model instead of "
        "your Claude account. To do it for one project only, use the file .claude/settings.local.json of this project. "
        "If the file already has content, keep it and add only the “env” part.",
        _claude_code, is_for_code=True,
    ),
    App(
        "open-webui", "Open WebUI",
        "With an administrator account, open Settings, then Connections. Click +, choose “OpenAI-Compatible (Chat "
        "Completions)”, fill in the address and the key, then Save. The model is then in the list of a new chat.",
        _open_webui,
    ),
    App(
        "other", "Other",
        "In the settings of your app, look for a “base URL”, a “server address” or a “custom provider”. "
        "Use the address of the kind that your app knows: OpenAI is the most common.",
        _other,
    ),
)


# --- The address ---


class AddressError(ValueError):
    """No address for this place, with the reason for the user."""


def is_open_to_network() -> bool:
    return not is_loopback_bind_host(settings.NADIR_GATEWAY_HOST)


def network_hosts() -> list[str]:
    """The “Addresses of this Mac” that another computer can use."""
    hosts = [host.strip() for host in settings.NADIR_GATEWAY_ALLOWED_HOSTS.split(",")]
    return [host for host in hosts if host and "*" not in host and host != DOCKER_HOST and not is_loopback_bind_host(host)]


def address_for(place: str, host: str = "", typed: str = "") -> str:
    """The address that an app uses from this place, without /v1.

    Raises:
        AddressError: with a message for the user.
    """
    if place == "typed":
        return _typed_address(typed)
    if place == "network":
        host = _network_host(host)
    elif place == "docker":
        host = DOCKER_HOST
    elif place == "mac":
        bound = settings.NADIR_GATEWAY_HOST
        host = _LOCAL_HOST if bound in _EVERY_ADDRESS or is_loopback_bind_host(bound) else bound
    else:
        raise AddressError("Choose where the app runs.")
    return f"http://{host}:{settings.NADIR_GATEWAY_PORT}"


def _network_host(host: str) -> str:
    hosts = network_hosts() if is_open_to_network() else []
    if not hosts:
        raise AddressError(
            "Nadir only answers this Mac for now. To use it from another computer, open Settings: choose “Devices on my "
            "network”, enter the addresses of this Mac, save, then restart Nadir."
        )
    return host if host in hosts else hosts[0]


def _typed_address(typed: str) -> str:
    found = _TYPED_ADDRESS.fullmatch(typed.strip())
    if not found or not 0 < int(found[2] or 1) <= 65_535:
        raise AddressError("Enter the whole address, for example https://ai.example.com or http://proxy.example.com:4000.")
    return found[1] + found[3].removesuffix("/v1")


# --- The window ---


def connection_for(instance: InferenceInstance, name: str, address: str) -> Connection:
    special = find_specialized(instance.server_config, name)
    longest = special.max_tokens if special else None
    return Connection(
        model=name,
        address=address,
        key=KEY_PLACEHOLDER if is_configured(GATEWAY_KEY_NAME) else NO_KEY,
        longest_answer=longest or values_in_use(instance.model_name, instance.server_config)["max_tokens"]["value"],
        context=context_tokens(instance),
        has_tools=can_use_tools(instance.model_name),
        sees_images=instance_reads_images(instance),
    )


def warnings_for(app: App, instance: InferenceInstance, to: Connection) -> list[str]:
    """Why this model suits this app badly. It never prevents from copying."""
    warnings = []
    if app.is_for_code and not to.has_tools:
        warnings.append(f"This model cannot use tools. {app.name} needs them to read and change your files.")
    if app.is_for_code and to.context and to.context < SHORTEST_CODING_CONTEXT:
        warnings.append(
            f"This model reads {to.context:,} tokens at most. It is short for {app.name}: "
            f"{SHORTEST_CODING_CONTEXT:,} or more is better."
        )
    if instance.status not in ("RUNNING", "LOADING"):
        warnings.append(
            "This model is asleep. The first answer takes longer."
            if instance.status == "STOPPED" and is_on_demand_lifecycle(instance.server_config)
            else "This model is off. Turn it on in Models before you use it."
        )
    return warnings


def as_text(content: str | Fields) -> str:
    return content if isinstance(content, str) else "\n".join(f"{label}: {value}" for label, value in content)


def text_for_colleague(app: App, to: Connection) -> str:
    """Everything to connect the app, for someone who cannot open Nadir. The key is not in it."""
    key = (
        f"Key: replace {KEY_PLACEHOLDER} with the key that you receive separately."
        if to.key == KEY_PLACEHOLDER else f"Key: none is needed. Keep “{NO_KEY}”, because some apps refuse an empty key."
    )
    return "\n".join([
        f"Connect {app.name} to the model {to.model}",
        "",
        f"Address: {to.address}",
        f"Model name: {to.model}",
        key,
        "",
        app.where,
        "",
        as_text(app.settings(to)),
    ])


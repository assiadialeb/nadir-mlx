"""Gateway routing errors and resolved upstream targets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from orchestrator.gateway.identity import Identity
from orchestrator.specialized_models import SpecializedModel
from orchestrator.translation import Translation

LaunchMode = Literal[
    "TEXT",
    "MULTIMODAL",
    "EMBEDDING",
    "RERANKER",
    "IMAGE",
    "TTS",
    "STT",
]

CHAT_COMPLETIONS_PATH = "/v1/chat/completions"
COMPLETIONS_PATH = "/v1/completions"
COUNT_TOKENS_PATH = "/v1/messages/count_tokens"
EMBEDDINGS_PATH = "/v1/embeddings"
RERANK_PATH = "/v1/rerank"
IMAGES_PATH = "/v1/images/generations"
IMAGE_EDITS_PATH = "/v1/images/edits"
IMAGE_VARIATIONS_PATH = "/v1/images/variations"
IMAGE_FILES_PATH = "/v1/images/files"
AUDIO_SPEECH_PATH = "/v1/audio/speech"
AUDIO_TRANSCRIPTIONS_PATH = "/v1/audio/transcriptions"
AUDIO_TRANSCRIPTIONS_STREAM_PATH = "/v1/audio/transcriptions/stream"
AUDIO_TRANSLATIONS_PATH = "/v1/audio/translations"

LAUNCH_MODE_API_PATH: dict[str, str] = {
    "TEXT": CHAT_COMPLETIONS_PATH,
    "MULTIMODAL": CHAT_COMPLETIONS_PATH,
    "EMBEDDING": EMBEDDINGS_PATH,
    "RERANKER": RERANK_PATH,
    "IMAGE": IMAGES_PATH,
    "TTS": AUDIO_SPEECH_PATH,
    "STT": AUDIO_TRANSCRIPTIONS_PATH,
}


@dataclass
class GatewayRouteError(Exception):
    """Structured routing failure returned to API clients."""

    status_code: int
    code: str
    message: str
    param: str | None = None
    headers: dict[str, str] | None = None

    def to_openai_error(self) -> dict[str, object]:
        from orchestrator.gateway.errors import openai_error_envelope

        return openai_error_envelope(
            self.message,
            self.code,
            param=self.param,
        )


@dataclass(frozen=True)
class GatewayTarget:
    """Resolved upstream MLX instance for a gateway alias."""

    alias: str
    instance_id: int
    launch_mode: str
    host: str
    port: int
    upstream_model: str
    api_path: str
    max_concurrent_upstream: int | None = None
    decode_concurrency: int | None = None
    # Only for a model that always thinks: its levels, and the one chosen in the options.
    reasoning_levels: tuple[str, ...] = ()
    reasoning_level: str = ""
    # The longest reasoning chosen in the options, in tokens. Only for the engine of the image models.
    thinking_limit: int | None = None
    # A Text model with a draft model: a JSON format cannot be imposed on it.
    refuses_json: bool = False
    # False for a text model that runs with the engine of the image models: it would ignore an image.
    reads_images: bool = True
    # The instructions and settings of the name that the app asked for, when it has some.
    special: SpecializedModel | None = field(default=None, repr=False)
    # The protection rules of the model. A specialized name has its own: see ``rules``.
    protection: tuple[str, ...] = ()
    # Summarize the long conversations. A specialized name has its own choice: see ``summarizes``.
    summarize: bool = False
    # Who the model says that it is. Only for a model that chats.
    identity: Identity | None = None
    # Only for a model made to translate (MLX-319).
    translation: Translation | None = None
    # The address of this engine on a helper (MLX-226). Empty on this Mac.
    helper: str = ""

    @property
    def rules(self) -> tuple[str, ...]:
        """The names of the protection rules that the requests for this name follow."""
        return tuple(self.special.protection) if self.special else self.protection

    @property
    def summarizes(self) -> bool:
        """Whether a summary replaces the start of the long conversations of this name (MLX-213)."""
        if self.translation:
            return False
        return self.special.summarize if self.special else self.summarize

    @property
    def base_url(self) -> str:
        return self.helper or f"http://{self.host}:{self.port}"

    @property
    def upstream_url(self) -> str:
        return f"{self.base_url}{self.api_path}"

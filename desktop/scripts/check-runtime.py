"""Load every package that a model server or the dashboard needs, with the Python of the app.

Also check that no package needs a more recent macOS than the one given.

Run by build-runtime.sh after it removed the unused files: a missing one stops the build here
instead of on the Mac of a user.
"""

import importlib
import re
import sys
from importlib.metadata import distributions

MODULES = (
    # Dashboard, gateway and MCP
    "django", "whitenoise", "psycopg", "fastapi", "uvicorn", "httpx", "mcp.server.fastmcp", "huggingface_hub",
    # Text, multimodal, embeddings, rerank
    "mlx.core", "torch", "transformers", "mlx_lm.server", "mlx_vlm.server", "mlx_embeddings", "xgrammar",
    "local_reranker", "sentence_transformers", "accelerate", "datasets", "cv2",
    # Speech and images
    "mlx_audio.stt", "mlx_audio.tts", "misaki.en", "en_core_web_sm", "espeakng_loader", "phonemizer",
    "miniaudio", "scipy.signal", "mflux.models.flux.variants",
)


def too_recent(packages, oldest: int) -> list[str]:
    """Packages made for a macOS after ``oldest``, from the tags of their wheel."""
    found = []
    for package in packages:
        tags = re.findall(r"^Tag: .*-macosx_(\d+)_", package.read_text("WHEEL") or "", re.MULTILINE)
        if tags and min(map(int, tags)) > oldest:
            found.append(f"{package.metadata['Name']}: made for macOS {min(map(int, tags))}")
    return found


def broken(modules) -> list[str]:
    found = []
    for name in modules:
        try:
            importlib.import_module(name)
        except Exception as exc:  # A broken package can raise anything.
            found.append(f"{name}: {type(exc).__name__}: {exc}")
    return found


def main(oldest: int) -> None:
    failures = too_recent(distributions(), oldest) + broken(MODULES)
    if failures:
        sys.exit("These packages cannot be in the app:\n" + "\n".join(failures))
    print(f"{len(MODULES)} packages load.")


if __name__ == "__main__":
    main(int(sys.argv[1]))

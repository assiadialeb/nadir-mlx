"""Load every package that a model server or the dashboard needs, with the Python of the app.

Also check that no package needs a more recent macOS than the one given, or a package that is not there.

Run by build-runtime.sh after it removed the unused files: a missing one stops the build here
instead of on the Mac of a user.
"""

import importlib
import re
import sys
from importlib.metadata import distributions

from packaging.requirements import Requirement

MODULES = (
    # Dashboard, gateway and MCP
    "django", "whitenoise", "psycopg", "fastapi", "uvicorn", "httpx", "mcp.server.fastmcp", "huggingface_hub",
    # Text, multimodal, embeddings, rerank
    "mlx.core", "torch", "transformers", "mlx_lm.server", "mlx_vlm.server", "mlx_embeddings", "xgrammar",
    "local_reranker", "sentence_transformers", "accelerate", "datasets", "cv2",
    # Speech and images
    "mlx_audio.stt", "mlx_audio.tts", "misaki.en", "en_core_web_sm", "espeakng_loader", "phonemizer",
    "miniaudio", "scipy.signal", "mflux.models.flux.variants",
    # Public quality tests of Benchmarks
    "lm_eval.models.openai_completions", "langdetect", "immutabledict", "nltk",
)


# As in orchestrator/vendor/lm_eval_runner.py.
QUALITY_TESTS = ("ifeval", "gsm8k")

# Asked for by a package, but left out on purpose: see requirements.txt.
NOT_WANTED = frozenset({"sqlitedict"})


def too_recent(packages, oldest: int) -> list[str]:
    """Packages made for a macOS after ``oldest``, from the tags of their wheel."""
    found = []
    for package in packages:
        tags = re.findall(r"^Tag: .*-macosx_(\d+)_", package.read_text("WHEEL") or "", re.MULTILINE)
        if tags and min(map(int, tags)) > oldest:
            found.append(f"{package.metadata['Name']}: made for macOS {min(map(int, tags))}")
    return found


def _plain(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def missing_packages(packages) -> list[str]:
    """Packages that another one asks for: requirements.txt is installed as it is, so it must list them all."""
    packages = list(packages)
    there = {_plain(package.metadata["Name"]) for package in packages} | NOT_WANTED
    asked = [(package.metadata["Name"], Requirement(line)) for package in packages for line in package.requires or []]
    return sorted(
        f"{name}: needs {wanted.name}, which is not in requirements.txt"
        for name, wanted in asked
        if _plain(wanted.name) not in there and (wanted.marker is None or wanted.marker.evaluate({"extra": ""}))
    )


def broken(modules) -> list[str]:
    found = []
    for name in modules:
        try:
            importlib.import_module(name)
        except Exception as exc:  # A broken package can raise anything.
            found.append(f"{name}: {type(exc).__name__}: {exc}")
    return found


def missing_tests(wanted) -> list[str]:
    """Public quality tests that lm-eval does not find. It only reads its list: nothing is downloaded."""
    from lm_eval.tasks import TaskManager

    return [f"lm_eval: no test named {name}" for name in sorted(set(wanted) - set(TaskManager().all_tasks))]


def main(oldest: int) -> None:
    failures = too_recent(distributions(), oldest) + missing_packages(distributions()) + broken(MODULES)
    if not failures:
        failures = missing_tests(QUALITY_TESTS)
    if failures:
        sys.exit("These packages cannot be in the app:\n" + "\n".join(failures))
    print(f"{len(MODULES)} packages load.")


if __name__ == "__main__":
    main(int(sys.argv[1]))

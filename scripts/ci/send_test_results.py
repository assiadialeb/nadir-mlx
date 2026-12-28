"""Send the JUnit reports of a CI run to Spectra (MLX-271, same script as Spectra's own, SPCTR-733).

Runs after the tests, whatever their result::

    python3 scripts/ci/send_test_results.py unit.xml e2e.xml

The reports become one run. Without any report, an empty one is sent: Spectra then shows a run without results.
Reads SPECTRA_URL, SPECTRA_API_KEY (the CI key of the repository), RESULTS_NAME, RESULTS_ATTRIBUTES (the
``key:value;key:value`` list of the ReportPortal launch), RESULTS_RUN_URL and RESULTS_RUN_NUMBER.

Always exits 0: the tests decide the result of the job, not Spectra. A refused or impossible upload is a warning of
the job and a line of its summary. Standard library only: it runs even when installing the requirements failed.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping

TIMEOUT_SECONDS = 180
_XML_DECLARATION = re.compile(r"^\s*<\?xml[^>]*\?>")
_FIELDS = ("commit", "event", "branch", "tag", "release", "suite")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """The key goes to the address the CI knows, never to another one."""

    def redirect_request(self, *_args: Any) -> None:
        return None


class NotSent(RuntimeError):
    """Why the results did not reach Spectra; the message never holds the key."""


def merged(paths: list[str]) -> str:
    """The reports as one: ``<testsuites>`` may hold others."""
    found = [Path(path) for path in paths if Path(path).is_file()]
    reports = (_XML_DECLARATION.sub("", path.read_text(encoding="utf-8")) for path in found)
    return f"<testsuites>{''.join(reports)}</testsuites>"


def upload(env: Mapping[str, str], report: str) -> dict[str, Any]:
    """The body of the request, described as the ReportPortal launch of the same run."""
    attributes = dict(pair.split(":", 1) for pair in env.get("RESULTS_ATTRIBUTES", "").split(";") if ":" in pair)
    return {
        "report": report, "name": env.get("RESULTS_NAME", ""), "run_url": env.get("RESULTS_RUN_URL", ""),
        "run_number": env.get("RESULTS_RUN_NUMBER", ""),
        **{name: attributes[name] for name in _FIELDS if attributes.get(name)},
    }


def send(env: Mapping[str, str], body: dict[str, Any]) -> dict[str, Any]:
    """Send the results and return the counters Spectra stored."""
    url, key = env.get("SPECTRA_URL", "").rstrip("/"), env.get("SPECTRA_API_KEY", "")
    if not url.startswith(("https://", "http://")) or not key:
        raise NotSent("the address of Spectra or its CI key is not set")
    opener = urllib.request.build_opener(_NoRedirect)
    request = urllib.request.Request(
        f"{url}/api/v1/ci/test-results/junit", data=json.dumps(body).encode("utf-8"), method="POST",
        headers={"X-CI-Key": key, "Content-Type": "application/json"})
    try:
        with opener.open(request, timeout=TIMEOUT_SECONDS) as response:
            return json.loads(response.read())["data"]
    except urllib.error.HTTPError as error:
        raise NotSent(f"Spectra answered HTTP {error.code}: {_reason(error)}") from None
    except (OSError, http.client.HTTPException) as error:
        raise NotSent(f"Spectra is unreachable: {getattr(error, 'reason', error)}") from None
    except (ValueError, KeyError, TypeError):
        raise NotSent("Spectra gave an answer that is not the one expected") from None


def _reason(error: urllib.error.HTTPError) -> str:
    try:
        text = str(json.loads(error.read()).get("error") or "")
    except (OSError, ValueError, AttributeError):
        text = ""
    return " ".join(text.split())[:300] or "no reason given"


def _say(env: Mapping[str, str], line: str, *, warning: bool = False) -> None:
    print(f"::warning::{line}" if warning else line)
    if summary := env.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(f"{'⚠️ ' if warning else ''}{line}\n\n")


def main(paths: list[str], env: Mapping[str, str] | None = None) -> int:
    env = os.environ if env is None else env
    if missing := [Path(path).name for path in paths if not Path(path).is_file()]:
        _say(env, f"No JUnit report was written: {', '.join(missing)}.", warning=True)
    try:
        data = send(env, upload(env, merged(paths)))
    except (NotSent, OSError, UnicodeDecodeError) as error:
        _say(env, f"The test results were not sent to Spectra: {error}.", warning=True)
        return 0
    _say(env, "Test results sent to Spectra: {total} tests, {passed} passed, {failed} failed, "
              "{skipped} skipped.".format_map(data))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

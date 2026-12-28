"""The CI sends its test results to Spectra, next to ReportPortal (MLX-271)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

pytestmark = pytest.mark.ticket("MLX-271")

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/ci/send_test_results.py"
SHA = "c0ffee1" * 5 + "abcde"
RUN_URL = "https://git.example.com/acme/shop/actions/runs/19"
SAMPLE = '''
import pytest

@pytest.mark.ticket("SHOP-1")
@pytest.mark.ac("SHOP-1:AC2")
def test_add():
    print("quiet when it passes")

def test_broken():
    print("said before the failure")
    assert False
'''


def _step(name: str) -> str:
    """The text of a step of the gate."""
    text = (ROOT / ".github/workflows/spectra.yml").read_text(encoding="utf-8")
    return text.split(f"- name: {name}\n")[1].split("\n      - ")[0]


@pytest.fixture
def spectra():
    """A Spectra that answers ``answer`` and keeps what it receives."""

    class Handler(BaseHTTPRequestHandler):
        answer = (201, {"data": {"total": 2, "passed": 1, "failed": 1, "skipped": 0}})
        received: list[tuple[str, dict]] = []

        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.received.append((self.headers["X-CI-Key"], body))
            self.send_response(self.answer[0])
            self.end_headers()
            self.wfile.write(json.dumps(self.answer[1]).encode("utf-8"))

        def log_message(self, *_args: object) -> None:
            """Quiet."""

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield Handler, f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def _send(url: str, *reports: Path) -> subprocess.CompletedProcess[str]:
    env = {"SPECTRA_URL": url, "SPECTRA_API_KEY": "the-ci-key", "RESULTS_NAME": "merge", "RESULTS_RUN_URL": RUN_URL,
           "RESULTS_ATTRIBUTES": f"ci:forge;branch:main;event:push;commit:{SHA}", "RESULTS_RUN_NUMBER": "19"}
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, reports)], env=env, capture_output=True, text=True,
                          check=False, timeout=60)


@pytest.mark.ac("MLX-271:AC1")
def test_ac1_the_gate_sends_the_report_of_the_tests_with_the_existing_key() -> None:
    step = _step("Send the test results to Spectra")
    assert "if: always() && job.status != 'cancelled'" in step and "continue-on-error: true" in step
    assert "SPECTRA_API_KEY: ${{ secrets.SPECTRA_CI_KEY }}" in step
    assert "RESULTS_NAME: ${{ steps.rp_launch.outputs.name }}" in step
    assert "RESULTS_ATTRIBUTES: ${{ steps.rp_launch.outputs.attributes }}" in step
    workflow = (ROOT / ".github/workflows/spectra.yml").read_text(encoding="utf-8")
    assert workflow.count('--junitxml="$RUNNER_TEMP/unit.xml"') == 2  # with and without ReportPortal
    assert 'send_test_results.py "$RUNNER_TEMP/unit.xml"' in step


@pytest.mark.ac("MLX-271:AC1")
def test_ac1_spectra_receives_the_run_and_its_report(spectra, tmp_path) -> None:
    handler, url = spectra
    report = tmp_path / "unit.xml"
    report.write_text('<?xml version="1.0"?><testsuites><testsuite name="pytest"/></testsuites>', encoding="utf-8")
    result = _send(url, report)
    assert result.returncode == 0 and "2 tests, 1 passed, 1 failed" in result.stdout
    [(key, body)] = handler.received
    assert key == "the-ci-key" and '<testsuite name="pytest"/>' in body.pop("report")
    assert body == {"name": "merge", "run_url": RUN_URL, "run_number": "19", "commit": SHA, "event": "push",
                    "branch": "main"}


@pytest.mark.ac("MLX-271:AC2")
def test_ac2_the_report_holds_the_marks_and_the_output_of_the_failures(tmp_path) -> None:
    (tmp_path / "test_sample.py").write_text(SAMPLE, encoding="utf-8")
    report = tmp_path / "unit.xml"
    env = {name: value for name, value in os.environ.items() if not name.startswith(("PYTEST_", "COV_", "RP_"))}
    subprocess.run([sys.executable, "-m", "pytest", "-c", str(ROOT / "pytest.ini"), "--rootdir", str(tmp_path),
                    "-o", "addopts=", "-p", "orchestrator.tests.plugins.vela_rp_marks", "-p", "no:cacheprovider", "-n", "2",
                    f"--junitxml={report}", str(tmp_path / "test_sample.py")],
                   cwd=ROOT, env=env, capture_output=True, check=False, timeout=120)
    text = report.read_text(encoding="utf-8")
    cases = {case.get("name"): case for case in ET.fromstring(text).iter("testcase")}
    assert {prop.get("name"): prop.get("value") for prop in cases["test_add"].iter("property")} == {
        "ticket": "SHOP-1", "ac": "SHOP-1:AC2", "test_case_id": "test_sample.py:test_add"}
    assert "said before the failure" in text and "quiet when it passes" not in text


@pytest.mark.ac("MLX-271:AC3")
def test_ac3_a_refusal_or_an_unreachable_spectra_is_a_warning(spectra) -> None:
    handler, url = spectra
    handler.answer = (401, {"error": "Invalid API key"})
    for address, said in ((url, "Spectra answered HTTP 401: Invalid API key"), ("http://127.0.0.1:9", "unreachable")):
        result = _send(address)
        assert result.returncode == 0 and "::warning::The test results were not sent" in result.stdout
        assert said in result.stdout and "the-ci-key" not in result.stdout + result.stderr


@pytest.mark.ac("MLX-271:AC4")
def test_ac4_the_agents_read_the_tests_in_spectra() -> None:
    config = (ROOT / ".vela/loop.yaml").read_text(encoding="utf-8")
    assert "test_suites: [full]" in config and "reportportal" not in config

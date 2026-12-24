"""Grafana in the list of monitoring tools, and its dashboard (MLX-219)."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import pytest

from orchestrator import otlp
from orchestrator.gateway import request_monitoring
from orchestrator.monitoring import checked_connection

pytestmark = pytest.mark.ticket("MLX-219")
DASHBOARD = Path(__file__).parents[2] / "docs" / "assets" / "nadir-grafana-dashboard.json"
CLOUD = "https://otlp-gateway-prod-eu-west-2.grafana.net/otlp"


@pytest.mark.ac("MLX-219:AC2")
@pytest.mark.parametrize(("given", "keys", "url", "headers"), [
    ({"address": "http://localhost:4318"}, "", "http://localhost:4318/v1/traces", {}),
    ({"address": "https://tempo.example.com", "api_key": "k"}, "k", "https://tempo.example.com/v1/traces", {"Authorization": "Bearer k"}),
    ({"address": CLOUD, "instance": "123", "api_key": "glc"}, "glc", f"{CLOUD}/v1/traces",
     {"Authorization": "Basic " + base64.b64encode(b"123:glc").decode()}),
])
def test_grafana_on_a_server_and_in_the_cloud(given, keys, url, headers) -> None:
    connection = checked_connection({"tool": "grafana", **given})
    assert (connection.url, connection.headers(keys)) == (url, headers)


def _queries() -> dict[str, list[str]]:
    panels = json.loads(DASHBOARD.read_text(encoding="utf-8"))["panels"]
    return {panel["title"]: [target["query"] for target in panel["targets"]] for panel in panels}


@pytest.mark.ac("MLX-219:AC4")
def test_the_dashboard_shows_each_measure_by_model() -> None:
    queries = _queries()
    for title in (
        "Requests of each model", "Errors", "Total time", "Time before the first word, average",
        "Tokens read", "Tokens written", "Tokens reused", "Refused by the protection rules",
    ):
        assert all("by (span.gen_ai.request.model" in query for query in queries[title]), title


@pytest.mark.ac("MLX-219:AC4")
def test_a_request_without_tokens_does_not_spoil_a_sum() -> None:
    for query in (query for some in _queries().values() for query in some):
        for name in re.findall(r"(?:sum|avg)_over_time\((.+?)\)", query):
            assert f"{name} != nil" in query


@pytest.mark.ac("MLX-219:AC5")
def test_the_dashboard_uses_only_measures_that_nadir_sends() -> None:
    sent = Path(request_monitoring.__file__).read_text(encoding="utf-8") + Path(otlp.__file__).read_text(encoding="utf-8")
    used = {name for some in _queries().values() for query in some for name in re.findall(r"span\.([a-z_.]+)", query)}
    assert used and all(f'"{name}"' in sent for name in used), used
    assert not {name for name in used if "message" in name or "input.value" in name}

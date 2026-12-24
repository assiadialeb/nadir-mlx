"""Tests for lm_eval_runner helpers."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from django.test import SimpleTestCase

from orchestrator.vendor.lm_eval_runner import (
    QUALITY_PRESETS,
    build_lm_eval_command,
    normalize_lm_eval_results,
    parse_lm_eval_output,
    run_lm_eval,
)


class LmEvalRunnerTests(SimpleTestCase):
    def test_build_lm_eval_command_targets_gateway(self) -> None:
        command = build_lm_eval_command(
            "127.0.0.1",
            11380,
            "my-alias",
            Path("/tmp/lm-eval-out"),
            preset="industry_lite",
        )
        joined = " ".join(command)
        self.assertIn("lm_eval", joined)
        self.assertIn("local-chat-completions", joined)
        self.assertIn("http://127.0.0.1:11380/v1/chat/completions", joined)
        self.assertIn("ifeval,gsm8k", joined)
        self.assertIn("--apply_chat_template", command)

    def test_normalize_lm_eval_results_extracts_task_metrics(self) -> None:
        raw = {
            "results": {
                "gsm8k": {"exact_match,strict-match": 0.74},
                "ifeval": {"prompt_level_strict_acc,none": 0.72},
            }
        }
        normalized = normalize_lm_eval_results(raw)
        self.assertAlmostEqual(normalized["tasks"]["gsm8k"]["exact_match"], 0.74)
        self.assertAlmostEqual(normalized["tasks"]["ifeval"]["prompt_level_strict_acc"], 0.72)

    def test_parse_lm_eval_output_reads_newest_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            older = tmp_path / "results_old.json"
            newer = tmp_path / "results_new.json"
            older.write_text(json.dumps({"results": {"mmlu": {"acc,none": 0.5}}}), encoding="utf-8")
            newer.write_text(json.dumps({"results": {"mmlu": {"acc,none": 0.61}}}), encoding="utf-8")
            parsed = parse_lm_eval_output(tmp_path)
        self.assertAlmostEqual(parsed["tasks"]["mmlu"]["acc"], 0.61)

    @patch("orchestrator.vendor.lm_eval_runner.is_lm_eval_available", return_value=False)
    def test_run_lm_eval_skips_when_package_missing(self, _mock_available: object) -> None:
        result = run_lm_eval("127.0.0.1", 11380, "alias", Path("/tmp/out"))
        self.assertTrue(result["skipped"])
        self.assertIn("were skipped", result["reason"])
        self.assertNotIn("pip", result["reason"])

    @patch("orchestrator.vendor.lm_eval_runner.missing_industry_dependencies", return_value=["langdetect"])
    @patch("orchestrator.vendor.lm_eval_runner.is_lm_eval_available", return_value=True)
    def test_run_lm_eval_skips_when_task_dependencies_missing(
        self,
        _mock_available: object,
        _mock_deps: object,
    ) -> None:
        result = run_lm_eval("127.0.0.1", 11380, "alias", Path("/tmp/out"))
        self.assertTrue(result["skipped"])
        self.assertIn("langdetect", result["reason"])

    @patch("orchestrator.vendor.lm_eval_runner.parse_lm_eval_output")
    @patch("orchestrator.vendor.lm_eval_runner.subprocess.run")
    @patch("orchestrator.vendor.lm_eval_runner.missing_industry_dependencies", return_value=[])
    @patch("orchestrator.vendor.lm_eval_runner.is_lm_eval_available", return_value=True)
    def test_run_lm_eval_exports_gateway_key_as_openai_api_key(
        self,
        _mock_available: object,
        _mock_deps: object,
        mock_run: MagicMock,
        mock_parse: MagicMock,
    ) -> None:
        mock_run.return_value = MagicMock(returncode=0, stderr="", stdout="")
        mock_parse.return_value = {"tasks": {}, "source": "lm_eval"}
        with patch.dict(os.environ, {"NADIR_GATEWAY_API_KEY": "bench-secret"}, clear=False):
            run_lm_eval("127.0.0.1", 11380, "alias", Path("/tmp/out"))
        env = mock_run.call_args.kwargs.get("env") or {}
        self.assertEqual(env.get("OPENAI_API_KEY"), "bench-secret")


@pytest.mark.ticket("MLX-181")
@pytest.mark.ac("MLX-181:AC1")
@pytest.mark.parametrize("preset", QUALITY_PRESETS)
@pytest.mark.parametrize("max_tokens", [None, 4096])
def test_lm_eval_never_gets_its_cache_option(tmp_path: Path, preset: str, max_tokens: int | None) -> None:
    """The cache opens files with sqlitedict, which can run the code of a prepared file (CVE-2024-35515)."""
    done = MagicMock(returncode=0, stderr="", stdout="")
    with (
        patch("orchestrator.vendor.lm_eval_runner.is_lm_eval_available", return_value=True),
        patch("orchestrator.vendor.lm_eval_runner.missing_industry_dependencies", return_value=[]),
        patch("orchestrator.vendor.lm_eval_runner.parse_lm_eval_output", return_value={}),
        patch("orchestrator.vendor.lm_eval_runner.subprocess.run", return_value=done) as started,
    ):
        run_lm_eval("127.0.0.1", 11380, "alias", tmp_path, preset=preset, max_tokens=max_tokens)
    arguments = started.call_args.args[0]
    assert "lm_eval" in arguments
    # "--use" too: lm-eval accepts the start of a name. "-c" can be followed by its value at once.
    assert [argument for argument in arguments if argument.startswith(("--use", "-c"))] == []

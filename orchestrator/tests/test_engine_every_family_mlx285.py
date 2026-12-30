"""MLX-285: which families of models get the faster GPU programs, seen on tiny models.

A family that borrows the block of another one (Kimi K2.5 from DeepSeek V3...) gets what the other gets.
The tiny models say that a family fits. A real model with large experts is still left to its engine: MOST_NUMBERS.
"""

import json
import os
import subprocess
import sys

import pytest

from orchestrator.tests import tiny_models

pytestmark = [
    pytest.mark.ticket("MLX-285"),
    pytest.mark.skipif(
        sys.platform != "darwin" or os.environ.get("NADIR_CI_STUB_MLX", "").strip().lower() in ("1", "true", "yes", "on"),
        reason="needs the GPU of a Mac",
    ),
]

# The families that answer at their ordinary speed. Take a line out when its family gets the programs.
_OWN_BLOCK = "its experts are in a block of its own"
ORDINARY = {
    "mlx_lm": {},
    "mlx_vlm": {"deepseek_v41": _OWN_BLOCK, "hy_v4": _OWN_BLOCK, "inkling": _OWN_BLOCK, "laguna": _OWN_BLOCK},
}
# Their experts are not in the shared block at all, so nothing speeds them up.
OTHER_BLOCKS = {
    "mlx_lm": ["dbrx", "nemotron_h", "phixtral"],
    "mlx_vlm": [
        "dbrx", "diffusion_gemma", "ergo", "mistral5", "mistral_large4", "moondream3", "nemotron_h", "openai_privacy_filter",
        "phixtral", "zaya1_vl",
    ],
}
# They choose their experts by the usual formula: the choice, the experts and their sum are in the programs (MLX-287).
_USUAL_CHOICE = {"gpt_oss", "mellum", "mixtral", "olmoe", "qwen2_moe", "qwen3_moe", "qwen3_next"}
WHOLE_BLOCKS = {
    "mlx_lm": _USUAL_CHOICE,
    "mlx_vlm": _USUAL_CHOICE | {
        "lfm2_moe", "qwen3_5_moe", "qwen3_omni_moe", "qwen3_vl_moe", "qwen4_exp", "qwen4_moe", "qwen4_moe_text",
    },
}
NOT_LOOKED_AT = {"lfm2": "it has no experts itself: lfm2_moe uses its code", "ming_image": "it makes images"}
QWEN4 = ["qwen4", "qwen4_text", "qwen4_exp", "qwen4_moe", "qwen4_moe_text"]


@pytest.fixture(scope="module")
def reports():
    """In processes of their own: the programs are put in the engines, and stay there."""
    also = {"mlx_lm": [], "mlx_vlm": ["lfm2_moe", *QWEN4]}
    running = {
        library: subprocess.Popen(
            [sys.executable, "-m", "orchestrator.tests.tiny_models", library, *more],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        for library, more in also.items()
    }
    answers = {library: process.communicate(timeout=120) for library, process in running.items()}
    for library, process in running.items():
        assert process.returncode == 0, answers[library][1].decode()
    return {library: json.loads(out) for library, (out, _errors) in answers.items()}


@pytest.mark.parametrize("library", ["mlx_lm", "mlx_vlm"])
def test_ac1_ac2_ac3_every_family_uses_the_programs_or_is_in_the_list(reports, library):
    failed = {
        family: seen["error"] for family, seen in reports[library].items() if "error" in seen and family not in NOT_LOOKED_AT
    }
    assert not failed, "These tiny models could not answer: complete tiny_models.py"

    dense = {"qwen4", "qwen4_text"}
    ordinary = {
        family for family, seen in reports[library].items()
        if family not in dense and family not in NOT_LOOKED_AT
        and not (seen["blocks"] and seen.get("experts", seen.get("whole")) == [True] * seen["blocks"])
    }
    assert ordinary == set(ORDINARY[library])


@pytest.mark.parametrize("library", ["mlx_lm", "mlx_vlm"])
def test_ac2_ac3_the_families_with_a_block_of_their_own_are_known(library):
    assert tiny_models.other_families(library) == OTHER_BLOCKS[library]


@pytest.mark.ticket("MLX-286")
@pytest.mark.parametrize("library", ["mlx_lm", "mlx_vlm"])
def test_mlx286_ac2_each_family_gets_the_numbers_of_its_engine(reports, library):
    compared = {family: seen["same"] for family, seen in reports[library].items() if "same" in seen}

    assert {"gpt_oss", "gemma4_text", "kimi_k3", "minimax_m3_vl", "qwen3_moe"} <= set(compared)
    assert [family for family, same in compared.items() if not same] == []


@pytest.mark.ticket("MLX-287")
@pytest.mark.parametrize("library", ["mlx_lm", "mlx_vlm"])
def test_mlx287_ac1_ac2_the_whole_block_is_in_the_programs_with_the_same_numbers(reports, library):
    seen = {family: seen for family, seen in reports[library].items() if "whole" in seen}

    assert set(seen) == WHOLE_BLOCKS[library]
    assert {family for family, one in seen.items() if one["whole"] != [True] * one["blocks"]} == set()
    # 16-bit numbers are rounded to 0.4 %, and the engine rounds them several times.
    assert {family: one["difference"] for family, one in seen.items() if one["difference"] > 0.015} == {}


@pytest.mark.ticket("MLX-288")
@pytest.mark.parametrize("library", ["mlx_lm", "mlx_vlm"])
def test_mlx288_ac1_ac4_the_experts_of_a_long_text_too(reports, library):
    assert [family for family, seen in reports[library].items() if not seen.get("every length", True)] == []


def test_ac4_every_model_type_of_qwen4_has_its_connections(reports):
    for model_type in QWEN4:
        used = reports["mlx_vlm"][model_type]["connections"]
        assert used and all(used), model_type


def test_ac1_the_large_families_are_looked_at(reports):
    assert {"qwen3_moe", "glm4_moe", "deepseek_v3", "mixtral", "gpt_oss"} <= set(reports["mlx_lm"])
    assert {"qwen3_5_moe", "glm4_moe", "deepseek_v4", "mistral4", "llama4"} <= set(reports["mlx_vlm"])

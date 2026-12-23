"""The virtual Mac made for one release, then deleted (MLX-179)."""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest
import yaml

from mlx_orchestrator.paths import CODE_DIR

pytestmark = pytest.mark.ticket("MLX-179")

SECRET = "one-job-secret"

GH = f"""#!/bin/bash
echo "gh $*" >> "$FAKE/calls"
case "$*" in
  "repo view"*) echo someone/nadir ;;
  *approval*) echo "${{POLICY:-all_external_contributors}}" ;;
  *git/ref/tags*) [ -n "${{TAG_EXISTS:-}}" ] ;;
  *commits/main*) echo abc123 ;;
  "release create"*) [ -f "$FAKE/vm" ] && exit "${{PUBLISH:-0}}"; exit 9 ;;
  "run list"*) echo 77 ;;
  "run watch"*) [ ! -f "$FAKE/vm" ] && exit "${{WATCH:-0}}"; exit 9 ;;
  *generate-jitconfig*) [ -z "${{NO_RUNNER:-}}" ] || exit 1; echo 42; echo {SECRET} ;;
esac
"""

# "$FAKE/vm" is there while the virtual Mac exists.
TART = """#!/bin/bash
echo "tart $*" >> "$FAKE/calls"
case "$*" in
  list*) cat "$FAKE/vm" 2>/dev/null || true ;;
  clone*) echo "$3" > "$FAKE/vm" ;;
  delete*) rm "$FAKE/vm" ;;
  *"/bin/bash -s"*) cat > "$FAKE/isolation.sh"; exit "${REACHES:-0}" ;;
  *check-job.sh*"chmod"*) cat > "$FAKE/check-job.sh" ;;
  *run.sh*)
    cat > "$FAKE/input"
    if [ -n "${INTERRUPT:-}" ]; then kill -INT "$PPID"; exit 130; fi
    exit "${JOB:-0}" ;;
esac
"""


@pytest.fixture
def runner(tmp_path):
    """The command, with a pretend GitHub, Tart and network."""
    scripts, programs = tmp_path / "nadir" / "desktop" / "scripts", tmp_path / "bin"
    scripts.mkdir(parents=True)
    programs.mkdir()
    shutil.copy2(CODE_DIR / "desktop" / "scripts" / "release-runner.sh", scripts)
    answers = {
        "gh": GH,
        "tart": TART,
        "softnet": "#!/bin/bash\n",
        "route": "#!/bin/bash\nprintf '    gateway: 192.0.2.1\\n  interface: en0\\n'\n",
        "ipconfig": "#!/bin/bash\necho 192.0.2.7\n",
    }
    for name, text in answers.items():
        (programs / name).write_text(text)
        (programs / name).chmod(0o755)
    (programs / "softnet").chmod(0o4755)

    (tmp_path / "notes.md").write_text("What is new\n")

    def run(*args: str, reply: str = "", **env: str) -> subprocess.CompletedProcess[str]:
        path = f"{programs}{os.pathsep}{os.environ['PATH']}"
        return subprocess.run(
            [str(scripts / "release-runner.sh"), *args],
            cwd=tmp_path, input=reply,
            env={**os.environ, "PATH": path, "FAKE": str(tmp_path), "NADIR_RUNNER_PAUSE": "0", **env},
            capture_output=True, text=True, check=False, timeout=60,
        )

    run.folder, run.programs = tmp_path, programs
    run.calls = lambda: (tmp_path / "calls").read_text()
    return run


def _nothing_left(runner) -> bool:
    calls = runner.calls()
    announced = "gh variable set" in calls
    return not (runner.folder / "vm").exists() and announced == ("gh variable delete" in calls)


@pytest.mark.ac("MLX-179:AC1")
def test_one_job_then_everything_is_deleted(runner) -> None:
    result = runner()
    assert result.returncode == 0, result.stderr
    assert "gh api -X DELETE repos/someone/nadir/actions/runners/42" in runner.calls()
    assert "gh variable set MAC_DMG_RUNNER" in runner.calls()
    assert _nothing_left(runner)


@pytest.mark.ac("MLX-179:AC1")
@pytest.mark.parametrize("problem", [{"JOB": "1"}, {"INTERRUPT": "1"}, {"NO_RUNNER": "1"}, {"REACHES": "1"}])
def test_everything_is_deleted_after_a_failure_or_ctrl_c(runner, problem) -> None:
    assert runner(**problem).returncode != 0
    assert "tart clone" in runner.calls()
    assert _nothing_left(runner)


@pytest.mark.ac("MLX-179:AC1")
def test_the_virtual_mac_of_another_run_is_kept(runner) -> None:
    (runner.folder / "vm").write_text("nadir-release-runner\n")
    result = runner()
    assert result.returncode == 1
    assert "already exists" in result.stderr
    assert (runner.folder / "vm").exists()


@pytest.mark.ac("MLX-179:AC2")
def test_it_stops_when_github_does_not_ask_for_an_approval(runner) -> None:
    result = runner(POLICY="first_time_contributors")
    assert result.returncode == 1
    assert "approval" in result.stderr
    assert "tart clone" not in runner.calls()


@pytest.mark.ac("MLX-179:AC2")
@pytest.mark.parametrize(
    ("repository", "event", "accepted"),
    [
        ("someone/nadir", "release", True),
        ("someone/nadir", "workflow_dispatch", True),
        ("someone/nadir", "pull_request", False),
        ("someone/nadir", "pull_request_target", False),
        ("someone/nadir", "push", False),
        ("other/nadir", "release", False),
    ],
)
def test_the_machine_only_accepts_a_release_or_a_run_by_hand(runner, repository, event, accepted) -> None:
    runner()
    result = subprocess.run(
        ["bash", str(runner.folder / "check-job.sh")],
        env={**os.environ, "GITHUB_REPOSITORY": repository, "GITHUB_EVENT_NAME": event},
        capture_output=True, check=False,
    )
    assert (result.returncode == 0) is accepted


@pytest.mark.ac("MLX-179:AC2")
def test_the_workflow_never_gives_a_pull_request_to_the_machine() -> None:
    jobs = yaml.safe_load((CODE_DIR / ".github/workflows/mac-app.yml").read_text())["jobs"]
    assert jobs["tests"]["runs-on"] == "macos-26"
    choice = " ".join(jobs["dmg"]["runs-on"].split())
    assert choice == (
        "${{ (github.event_name == 'release' || github.event_name == 'workflow_dispatch')"
        " && vars.MAC_DMG_RUNNER || 'macos-26' }}"
    )


@pytest.mark.ac("MLX-179:AC3")
def test_the_virtual_mac_gets_no_folder_and_only_the_internet(runner) -> None:
    runner()
    start = next(line for line in runner.calls().splitlines() if line.startswith("tart run"))
    assert "--net-softnet-block=@host" in start
    assert "--no-clipboard" in start
    assert "--dir" not in start


@pytest.mark.ac("MLX-179:AC3")
@pytest.mark.parametrize(
    ("answer", "here", "isolated"),
    [
        ("timed out", "192.0.2.7", True),
        ("Connection refused", "192.0.2.7", False),
        ("succeeded!", "192.0.2.7", False),
        ("timed out", "", False),
    ],
)
def test_a_machine_that_answers_is_reachable(runner, answer, here, isolated) -> None:
    runner()
    (runner.programs / "curl").write_text("#!/bin/bash\n")
    (runner.programs / "nc").write_text(f"#!/bin/bash\necho '{answer}' >&2\n")
    for name in ("curl", "nc"):
        (runner.programs / name).chmod(0o755)
    result = subprocess.run(
        ["bash", str(runner.folder / "isolation.sh"), "192.0.2.1", here],
        env={**os.environ, "PATH": f"{runner.programs}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True, check=False,
    )
    assert (result.returncode == 0) is isolated


@pytest.mark.ac("MLX-179:AC3")
def test_it_stops_without_the_isolated_network(runner) -> None:
    (runner.programs / "softnet").chmod(0o755)
    assert runner().returncode == 1
    assert not (runner.folder / "calls").exists()


@pytest.mark.ac("MLX-179:AC4")
def test_the_key_of_the_runner_only_goes_through_the_input(runner) -> None:
    result = runner()
    assert (runner.folder / "input").read_text() == f"{SECRET}\n"
    assert SECRET not in result.stdout + result.stderr + runner.calls()


@pytest.mark.ac("MLX-179:AC6")
def test_the_documentation_gives_the_command_and_the_way_back() -> None:
    guide = (CODE_DIR / "desktop" / "README.md").read_text()
    assert "desktop/scripts/release-runner.sh" in guide
    assert "To go back to GitHub" in guide
    assert "publish-dmg.sh v0.6.0" in guide


RELEASE = ("v1.2.3", "notes.md")


@pytest.mark.ac("MLX-179:AC5")
def test_one_command_publishes_the_release_and_waits_for_its_files(runner) -> None:
    result = runner(*RELEASE, reply="y\n")
    assert result.returncode == 0, result.stderr
    calls = runner.calls()
    create = next(line for line in calls.splitlines() if line.startswith("gh release create"))
    assert create.startswith("gh release create v1.2.3 --repo someone/nadir --target abc123")
    assert "--latest=false" in create
    assert "--prerelease" not in create
    assert calls.index("gh variable set") < calls.index(create) < calls.index("run.sh")
    assert "gh run watch 77" in calls
    assert "v1.2.3 is ready" in result.stdout
    assert _nothing_left(runner)


@pytest.mark.ac("MLX-179:AC5")
def test_a_pre_release_is_published_as_such(runner) -> None:
    assert runner("v1.2.3-beta.1", "notes.md", reply="y\n").returncode == 0
    assert "--prerelease" in runner.calls()


@pytest.mark.ac("MLX-179:AC5")
@pytest.mark.parametrize(
    ("args", "reply", "env"),
    [
        (RELEASE, "n\n", {}),
        (RELEASE, "", {}),
        (RELEASE, "y\n", {"TAG_EXISTS": "1"}),
        (RELEASE, "y\n", {"REACHES": "1"}),
        (("v1.2.3",), "y\n", {}),
        (("1.2.3", "notes.md"), "y\n", {}),
        (("v1.2.3", "missing.md"), "y\n", {}),
    ],
)
def test_nothing_is_published_without_a_yes_and_a_working_machine(runner, args, reply, env) -> None:
    assert runner(*args, reply=reply, **env).returncode != 0
    calls = runner.folder / "calls"
    assert not calls.exists() or "release create" not in calls.read_text()
    assert not (runner.folder / "vm").exists()


@pytest.mark.ac("MLX-179:AC5")
@pytest.mark.parametrize("problem", [{"PUBLISH": "1"}, {"WATCH": "1"}])
def test_a_release_without_its_files_is_not_said_ready(runner, problem) -> None:
    result = runner(*RELEASE, reply="y\n", **problem)
    assert result.returncode != 0
    assert "is ready" not in result.stdout
    assert _nothing_left(runner)

"""The command that attaches a .dmg built on this Mac to a release (MLX-157)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from mlx_orchestrator.paths import CODE_DIR

pytestmark = [pytest.mark.ticket("MLX-157"), pytest.mark.ac("MLX-157:AC1")]

TAG = "v1.2.3"
DMG = "Nadir-MLX-1.2.3.dmg"

MAKE_DMG = f"""#!/bin/bash
set -e
build="$(cd "$(dirname "$0")/.." && pwd)/build"
mkdir -p "$build" && cd "$build"
cp ../code.txt {DMG}
shasum -a 256 {DMG} > {DMG}.sha256
"""

# Answers like GitHub from the files of $FAKE, and writes there what it receives.
GH = """#!/bin/bash
echo "$*" >> "$FAKE/calls"
case "$*" in
  *"--json assets"*) cat "$FAKE/assets" ;;
  *"--json body"*) cat "$FAKE/notes" ;;
  *"--json isPrerelease"*) cat "$FAKE/is-prerelease" ;;
  "release list"*) cat "$FAKE/latest" ;;
  "release edit"*"--latest") echo "$3" > "$FAKE/latest" ;;
  "release upload"*) shift 3; cp "$@" "$FAKE/"; for file in "$@"; do basename "$file" >> "$FAKE/assets"; done ;;
  "release edit"*) cat > "$FAKE/new-notes" ;;
esac
"""


def _program(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


@pytest.fixture
def release(tmp_path):
    """A checkout whose code is newer than its tag, and a pretend GitHub."""
    checkout, fake = tmp_path / "checkout", tmp_path / "fake"
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]

    def git(*args: str) -> None:
        subprocess.run(["git", *identity, *args], cwd=checkout, check=True, capture_output=True)

    scripts = checkout / "desktop" / "scripts"
    _program(scripts / "make-dmg.sh", MAKE_DMG)
    for name in ("publish-dmg.sh", "make-latest.sh"):
        shutil.copy2(CODE_DIR / "desktop" / "scripts" / name, scripts)
    code = checkout / "desktop" / "code.txt"
    code.write_text("released")
    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "release")
    git("tag", TAG)
    git("clone", "-q", "--bare", ".", str(tmp_path / "origin.git"))
    git("remote", "add", "origin", str(tmp_path / "origin.git"))
    code.write_text("being edited")

    _program(fake / "bin" / "gh", GH)
    _program(fake / "bin" / "swift", '#!/bin/bash\necho "swift $*" >> "$FAKE/calls"\nexit "${SWIFT:-0}"\n')
    (fake / "assets").write_text("")
    (fake / "notes").write_text("What is new\n")
    (fake / "is-prerelease").write_text("false\n")
    (fake / "latest").write_text("v1.2.2\n")

    def publish(*args: str, **env: str) -> subprocess.CompletedProcess[str]:
        path = f"{fake / 'bin'}{os.pathsep}{os.environ['PATH']}"
        return subprocess.run(
            [str(scripts / "publish-dmg.sh"), *args],
            env={**os.environ, "PATH": path, "FAKE": str(fake), **env},
            capture_output=True, text=True, check=False,
        )

    publish.fake, publish.checkout = fake, checkout
    return publish


def _worktrees(checkout: Path) -> int:
    listing = subprocess.run(
        ["git", "worktree", "list"], cwd=checkout, capture_output=True, text=True, check=True
    )
    return len(listing.stdout.splitlines())


def test_the_file_attached_holds_the_code_of_the_tag(release) -> None:
    result = release(TAG)
    assert result.returncode == 0, result.stderr
    assert (release.fake / DMG).read_text() == "released"
    assert (release.fake / f"{DMG}.sha256").is_file()
    assert (release.checkout / "desktop" / "code.txt").read_text() == "being edited"
    assert _worktrees(release.checkout) == 1


def test_the_notes_say_once_that_the_app_is_not_signed(release) -> None:
    release(TAG)
    notes = (release.fake / "new-notes").read_text()
    assert notes.startswith("What is new\n\nThe Mac app is not signed by Apple yet")

    (release.fake / "new-notes").unlink()
    (release.fake / "notes").write_text(notes)
    (release.fake / "assets").write_text("")
    assert release(TAG).returncode == 0
    assert not (release.fake / "new-notes").exists()


def test_a_file_already_attached_is_kept(release) -> None:
    (release.fake / "assets").write_text(f"other.txt\n{DMG}\n")
    result = release(TAG)
    assert result.returncode == 1
    assert "already has" in result.stderr
    assert "swift" not in (release.fake / "calls").read_text()


def test_nothing_is_attached_when_a_swift_test_fails(release) -> None:
    assert release(TAG, SWIFT="1").returncode != 0
    assert "release upload" not in (release.fake / "calls").read_text()
    assert _worktrees(release.checkout) == 1


def test_a_dry_run_attaches_nothing(release) -> None:
    result = release("--dry-run", TAG)
    assert result.returncode == 0, result.stderr
    assert (release.checkout / "desktop" / "build" / DMG).read_text() == "released"
    assert "release" not in (release.fake / "calls").read_text()


@pytest.mark.parametrize("args", [(), ("1.2.3",), (TAG, "more"), ("--dry-run",)])
def test_a_wrong_call_explains_how_to_use_it(release, args) -> None:
    result = release(*args)
    assert result.returncode == 2
    assert "Usage" in result.stderr


def test_an_unknown_tag_attaches_nothing(release) -> None:
    assert release("v9.9.9").returncode != 0
    assert "release upload" not in (release.fake / "calls").read_text()


@pytest.mark.ticket("MLX-161")
@pytest.mark.ac("MLX-161:AC1")
def test_the_update_is_offered_last_and_only_with_a_public_key(release) -> None:
    assert release(TAG).returncode == 0
    assert not (release.fake / "appcast.xml").exists()

    desktop = release.checkout / "desktop"
    (desktop / "update-public-key.txt").write_text("key")
    _program(desktop / "scripts" / "appcast.py", '#!/bin/bash\ncat "$4" > "$6"\necho "$1 $(basename "$2")" >> "$6"\n')
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    for command in (["add", "."], ["commit", "-q", "-m", "key"], ["tag", "-f", TAG], ["push", "-qf", "origin", TAG]):
        subprocess.run([*git, *command], cwd=release.checkout, check=True, capture_output=True)

    (release.fake / "assets").write_text("")
    result = release(TAG)

    assert result.returncode == 0, result.stderr
    assert (release.fake / "appcast.xml").read_text() == f"What is new\n{TAG} {DMG}\n"
    calls = (release.fake / "calls").read_text().splitlines()
    assert [call for call in calls if "upload" in call][-1].endswith("appcast.xml")
    # MLX-175: the installed apps look at the latest release, so nothing comes after.
    assert calls[-1] == f"release edit {TAG} --latest"


# --- The latest release (MLX-175) ---


def _make_latest(release, *args: str) -> tuple[subprocess.CompletedProcess[str], str]:
    """The answer, and the release that is the latest after it."""
    fake = release.fake
    result = subprocess.run(
        [str(release.checkout / "desktop" / "scripts" / "make-latest.sh"), *args],
        env={**os.environ, "PATH": f"{fake / 'bin'}{os.pathsep}{os.environ['PATH']}", "FAKE": str(fake)},
        capture_output=True, text=True, check=False,
    )
    return result, (fake / "latest").read_text().strip()


@pytest.mark.ticket("MLX-175")
@pytest.mark.ac("MLX-175:AC1")
@pytest.mark.ac("MLX-175:AC2")
@pytest.mark.ac("MLX-175:AC3")
def test_a_release_is_the_latest_only_with_all_its_files(release) -> None:
    (release.checkout / "desktop" / "update-public-key.txt").write_text("key")
    attached = release.fake / "assets"
    for name in (DMG, f"{DMG}.sha256", "appcast.xml"):
        result, latest = _make_latest(release, TAG)
        assert (result.returncode, latest) == (1, "v1.2.2")
        assert f"{name} is not attached" in result.stderr
        attached.write_text(f"{attached.read_text()}{name}\n")
    result, latest = _make_latest(release, TAG)
    assert (result.returncode, latest) == (0, TAG), result.stderr


@pytest.mark.ticket("MLX-175")
@pytest.mark.ac("MLX-175:AC3")
def test_the_former_release_stays_the_latest_when_the_build_fails(release) -> None:
    assert release(TAG, SWIFT="1").returncode != 0
    assert (release.fake / "latest").read_text() == "v1.2.2\n"
    assert release(TAG).returncode == 0
    assert (release.fake / "latest").read_text() == f"{TAG}\n"


@pytest.mark.ticket("MLX-175")
@pytest.mark.ac("MLX-175:AC4")
def test_a_pre_release_is_never_the_latest(release) -> None:
    (release.fake / "is-prerelease").write_text("true\n")
    result = release(TAG)
    assert result.returncode == 0, result.stderr
    assert "pre-release" in result.stdout
    assert (release.fake / "latest").read_text() == "v1.2.2\n"


@pytest.mark.ticket("MLX-175")
@pytest.mark.parametrize(("before", "after"), [("v1.10.0", "v1.10.0"), ("v1.2.3", TAG), ("", TAG)])
def test_an_older_version_does_not_take_the_place_of_a_newer_one(release, before, after) -> None:
    (release.fake / "assets").write_text(f"{DMG}\n{DMG}.sha256\n")
    (release.fake / "latest").write_text(f"{before}\n")
    result, latest = _make_latest(release, TAG)
    assert (result.returncode, latest) == (0, after), result.stderr
    assert _make_latest(release)[0].returncode == 2


@pytest.mark.ticket("MLX-175")
@pytest.mark.ac("MLX-175:AC2")
@pytest.mark.ac("MLX-175:AC5")
def test_the_workflow_and_the_guide_follow_the_same_order() -> None:
    workflow = (CODE_DIR / ".github" / "workflows" / "mac-app.yml").read_text()
    assert workflow.rstrip().endswith('run: desktop/scripts/make-latest.sh "$TAG"')
    assert "--latest=false" in (CODE_DIR / "desktop" / "README.md").read_text()

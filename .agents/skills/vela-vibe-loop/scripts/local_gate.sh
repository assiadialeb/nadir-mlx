#!/usr/bin/env bash
# Local gate for the vela-vibe-loop skill.
# Runs the tests, then Spectra's own checks from the spectra-lint image (lint, complexity,
# duplication, secrets, dependencies, SAST) on the current branch, and writes
# .vela/gate-report.json.
#
# Exit codes: 0 = all checks passed, 1 = at least one failed,
#             2 = nothing failed but at least one check was skipped (not green).
#
# Configuration via environment (defaults in brackets):
#   BASE_BRANCH         [main]
#   TEST_CMD            [pytest -q --junitxml=.vela/junit.xml]
#   LINT_CMD            [] (empty = the quality conditions of the spectra-lint image)
#   SPECTRA_LINT_IMAGE  [] (empty = the first line of .spectra-lint, else the newest
#                       git.vela-labs.net/vela-dist/spectra-lint image Docker already has)
#
# The image needs only Docker: no linter or scanner is installed on the machine. It runs through
# the repository's wrapper (scripts/spectra, else spectra on the PATH) when there is one, else
# straight from Docker, with the code mounted read only. Without an image the four checks are
# skipped with the command that pulls it.
set -uo pipefail

BASE_BRANCH="${BASE_BRANCH:-main}"
TEST_CMD="${TEST_CMD:-pytest -q --junitxml=.vela/junit.xml}"
LINT_CMD="${LINT_CMD:-}"
LINT_IMAGE_REPO="git.vela-labs.net/vela-dist/spectra-lint"
PULL_HINT="docker pull $LINT_IMAGE_REPO:latest (https://git.vela-labs.net/vela-dist/-/packages/container/spectra-lint/latest), then run the gate again"
export AGENT_NO_ANALYTICS=1

OUT=".vela"
mkdir -p "$OUT"
# Remove previous reports so scanners never read their own output.
rm -f "$OUT"/*.json "$OUT"/*.log "$OUT"/*.xml
REPORT="$OUT/gate-report.json"
HEAD_SHA="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
MERGE_BASE="$(git merge-base "origin/$BASE_BRANCH" HEAD 2>/dev/null || git merge-base "$BASE_BRANCH" HEAD 2>/dev/null || echo "")"

# A read loop rather than mapfile: macOS ships bash 3.2, which has no mapfile.
CHANGED=()
while IFS= read -r f; do
  [ -n "$f" ] && CHANGED+=("$f")
done < <(
  {
    if [ -n "$MERGE_BASE" ]; then git diff --name-only --diff-filter=ACMR "$MERGE_BASE"; fi
    git diff --name-only --diff-filter=ACMR --cached
    git ls-files --others --exclude-standard
  } | sort -u
)

RESULTS=()
FAILED=0
SKIPPED=0

record() { # name status detail
  local detail="${3//\\/\\\\}"; detail="${detail//\"/\\\"}"
  RESULTS+=("{\"check\":\"$1\",\"status\":\"$2\",\"detail\":\"$detail\"}")
  case "$2" in fail) FAILED=1 ;; skipped) SKIPPED=1 ;; esac
  printf '%-10s %-8s %s\n' "$1" "$2" "$3"
}

have() { command -v "$1" >/dev/null 2>&1; }

# 1. Tests
if [ -n "$TEST_CMD" ]; then
  if bash -c "$TEST_CMD" >"$OUT/tests.log" 2>&1; then record tests pass "$TEST_CMD"
  else record tests fail "see $OUT/tests.log"; fi
else record tests skipped "TEST_CMD empty"; fi

# 2. Lint, when the repository has its own command; else from the image below
if [ -n "$LINT_CMD" ]; then
  if bash -c "$LINT_CMD" >"$OUT/lint.log" 2>&1; then record lint pass "$LINT_CMD"
  else record lint fail "see $OUT/lint.log"; fi
fi

# 3-5. The spectra-lint image: secrets, dependencies (check "trivy"), SAST and, without LINT_CMD,
# the quality conditions of the gate (check "lint")
IMAGE_CHECKS="secrets trivy sast"
[ -n "$LINT_CMD" ] || IMAGE_CHECKS="lint $IMAGE_CHECKS"
LINT_ARGS=(lint --changed --base "$BASE_BRANCH" --with secrets,sast,sca --format json)

SPECTRA_CMD=""
if [ -x scripts/spectra ]; then SPECTRA_CMD="scripts/spectra"
elif have spectra; then SPECTRA_CMD="spectra"; fi

skip_image_checks() { # detail
  local c
  for c in $IMAGE_CHECKS; do record "$c" skipped "$1"; done
}

# The image: SPECTRA_LINT_IMAGE, else the pin of .spectra-lint, else the newest one Docker has
# (latest by its digest, else the highest version tag).
lint_image() {
  local image="${SPECTRA_LINT_IMAGE:-}"
  if [ -z "$image" ] && [ -f .spectra-lint ]; then
    image="$(sed -n '1{s/#.*//;s/[[:space:]]//g;p;}' .spectra-lint)"
  fi
  if [ -z "$image" ] && have docker; then
    image="$(docker image inspect --format '{{range .RepoDigests}}{{println .}}{{end}}' \
      "$LINT_IMAGE_REPO:latest" 2>/dev/null | grep "^$LINT_IMAGE_REPO@" | head -1)"
    [ -n "$image" ] || image="$(docker image ls --format '{{.Repository}}:{{.Tag}}' "$LINT_IMAGE_REPO" \
      2>/dev/null | grep -E ':[0-9]+\.[0-9]+\.[0-9]+$' | sort -t: -k2 -V | tail -1)"
  fi
  printf '%s' "$image"
}

# The image on the repository, as the wrapper of Spectra runs it; status 4 when it cannot run.
run_image() { # image
  if [ -n "$SPECTRA_CMD" ]; then
    SPECTRA_LINT_IMAGE="$1" "$SPECTRA_CMD" "${LINT_ARGS[@]}"
    return
  fi
  have docker && docker info >/dev/null 2>&1 || { echo "docker is not running" >&2; return 4; }
  docker image inspect "$1" >/dev/null 2>&1 || docker pull --quiet "$1" >/dev/null || return 4
  local root common cache status=0
  root="$(git rev-parse --show-toplevel)"
  common="$(git rev-parse --path-format=absolute --git-common-dir)"
  cache="${SPECTRA_LINT_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/spectra-lint}"
  mkdir -p "$cache"
  local options=(--rm --user "$(id -u):$(id -g)" --cap-drop ALL --security-opt no-new-privileges
                 --volume "$root:/workspace:ro" --workdir /workspace
                 --volume "$cache:/cache" --env SPECTRA_LINT_CACHE=/cache)
  # A worktree's repository lives outside it: mounted at the same path, as its .git file says.
  case "$common" in "$root"/*) ;; *) options+=(--volume "$common:$common:ro") ;; esac
  docker run "${options[@]}" "$1" "${LINT_ARGS[@]:1}" || status=$?
  [ "$status" -lt 125 ] || return 4
  return "$status"
}

# One run of the image; CRITICAL and HIGH block, as in the Spectra CI gate.
checks_from_image() {
  local image rc=0 json="$OUT/security.json"
  image="$(lint_image)"
  if [ -z "$image" ]; then
    skip_image_checks "no spectra-lint image: $PULL_HINT"
    return
  fi
  run_image "$image" >"$json" 2>"$OUT/security.log" || rc=$?
  case $rc in
    0|1) ;;
    4) skip_image_checks "Docker or the image $image unavailable (see $OUT/security.log): start Docker, or $PULL_HINT"
       return ;;
    *) skip_image_checks "spectra-lint incomplete (status $rc), see $OUT/security.log"
       return ;;
  esac
  local check status detail
  while IFS=$'\t' read -r check status detail; do
    case " $IMAGE_CHECKS " in *" $check "*) record "$check" "$status" "$detail" ;; esac
  done < <(python3 - "$json" "$image" <<'PY'
import json
import sys

with open(sys.argv[1], encoding='utf-8') as handle:
    report = json.load(handle)
image = sys.argv[2]
findings = report.get('findings') or []
gate = report.get('gate') or {}
security = str(gate.get('security') or '')
quality = [item for item in gate.get('conditions') or [] if not str(item.get('metric', '')).startswith('spectra_')]
if gate.get('expected') == 'unknown':
    print(f"lint\tskipped\tspectra-lint could not predict the gate: {gate.get('reason') or 'no reason given'}")
elif quality:
    failed = '; '.join(f"{item.get('label')}: {item.get('actual')} (limit {item.get('threshold')})" for item in quality)
    print(f'lint\tfail\t{failed}, see .vela/security.json')
else:
    print(f'lint\tpass\t{image}: quality conditions of the gate met on the new code')
for check, area, label, key in (('secrets', 'Secrets', 'secrets', None),
                                ('trivy', 'Dependencies', 'dependencies', 'SCA'),
                                ('sast', 'Security', 'SAST', 'SAST')):
    found = [item for item in findings if item.get('area') == area
             and (key is None or str(item.get('severity', '')).upper() in ('CRITICAL', 'HIGH'))]
    if found:
        print(f'{check}\tfail\t{len(found)} {label} finding(s) in the new code, see .vela/security.json')
    elif key and f'{key} is off for this repository' in security:
        print(f'{check}\tpass\t{label} off for this repository in Spectra')
    else:
        print(f'{check}\tpass\tspectra-lint: no blocking {label} finding in the new code')
PY
)
}

checks_from_image

# 6. Conventional Commits on this branch (Spectra dev health)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VALIDATOR="$SCRIPT_DIR/validate_commit_msg.sh"
if [ ! -x "$VALIDATOR" ]; then
  record commits skipped "validate_commit_msg.sh missing"
elif [ -z "$MERGE_BASE" ]; then
  record commits skipped "no merge base"
else
  bad_subjects=()
  while IFS= read -r sha; do
    subject="$(git log -1 --format=%s "$sha")"
    if ! printf '%s\n' "$subject" | "$VALIDATOR" --subject 2>/dev/null; then
      bad_subjects+=("$sha $subject")
    fi
  done < <(git rev-list --no-merges "$MERGE_BASE..HEAD")
  if [ ${#bad_subjects[@]} -eq 0 ]; then
    record commits pass "Conventional Commits"
  else
    detail=$(printf '%s; ' "${bad_subjects[@]}")
    record commits fail "non-CC subjects: ${detail%; }"
  fi
fi

# Report
{
  printf '{"head":"%s","merge_base":"%s","changed_files":%d,"checks":[' \
    "$HEAD_SHA" "$MERGE_BASE" "${#CHANGED[@]}"
  (IFS=,; printf '%s' "${RESULTS[*]}")
  printf ']}\n'
} >"$REPORT"
echo "report: $REPORT (HEAD $HEAD_SHA)"

if [ $FAILED -ne 0 ]; then exit 1; fi
if [ $SKIPPED -ne 0 ]; then exit 2; fi
exit 0

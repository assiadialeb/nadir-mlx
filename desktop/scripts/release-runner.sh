#!/bin/bash
# Build the .dmg of a release on a clean virtual Mac, made for one job then deleted.
# Start it, then publish the release: see "Release" in desktop/README.md. Ctrl+C stops it.
#   release-runner.sh
set -euo pipefail

if [ $# -ne 0 ]; then
  echo "Usage: release-runner.sh" >&2
  exit 2
fi

# macOS 26, like the runner of GitHub, with the Swift tools. About 27 GB to download once.
image="${NADIR_RUNNER_IMAGE:-ghcr.io/cirruslabs/macos-tahoe-base@sha256:f747a1980f560701c3f91ea5559371df4d12d2ff78a4b0bf34ba2d48135bb51a}"
vm="nadir-release-runner"
variable="MAC_DMG_RUNNER"
runner_id=""
started=no
announced=no

stop() { echo "$1" >&2; exit 1; }

for program in gh tart softnet; do
  command -v "$program" > /dev/null || stop "$program is missing: see Release in desktop/README.md."
done
# Softnet starts as root to create the network of the virtual Mac, then gives up that right.
[ -u "$(command -v softnet)" ] || stop "softnet has no right to create a network: see Release in desktop/README.md."

cd "$(dirname "$0")/../.."
repo="$(gh repo view --json nameWithOwner --jq .nameWithOwner)"

# Without it, the pull request of a known contributor starts its jobs alone.
policy="$(gh api "repos/$repo/actions/permissions/fork-pr-contributor-approval" --jq .approval_policy)"
[ "$policy" = all_external_contributors ] ||
  stop "GitHub must ask for your approval for all external contributors: see Release in desktop/README.md."

if tart list --source local --quiet | grep -qxF "$vm"; then
  stop "The virtual Mac $vm already exists. If no other release-runner.sh is running: tart stop $vm; tart delete $vm"
fi

# shellcheck disable=SC2329  # Called by the trap.
cleanup() {
  trap '' INT TERM HUP
  if [ "$announced" = yes ] && ! gh variable delete "$variable" --repo "$repo"; then
    echo "Delete the variable $variable on GitHub: Settings > Secrets and variables > Actions." >&2
  fi
  # GitHub removes it alone after its job.
  if [ -n "$runner_id" ]; then
    gh api -X DELETE "repos/$repo/actions/runners/$runner_id" > /dev/null 2>&1 || true
  fi
  if [ "$started" = yes ]; then tart stop "$vm" > /dev/null 2>&1 || true; fi
  if tart list --source local --quiet | grep -qxF "$vm"; then
    if tart delete "$vm"; then echo "The virtual Mac is deleted."; fi
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP

echo "Making the virtual Mac…"
tart clone "$image" "$vm"
tart set "$vm" --cpu 6 --memory 12288 --random-mac

# No folder of this Mac, no clipboard, and only the public Internet.
tart run "$vm" --no-graphics --no-audio --no-clipboard --net-softnet --net-softnet-block=@host &
started=yes

ready=no
for _ in $(seq 60); do
  if tart exec "$vm" true > /dev/null 2>&1; then ready=yes; break; fi
  sleep "${NADIR_RUNNER_PAUSE:-3}"
done
[ "$ready" = yes ] || stop "The virtual Mac did not start."

# This Mac is blocked, and it was the one answering for the names of the sites.
tart exec "$vm" sudo networksetup -setdnsservers Ethernet 1.1.1.1 9.9.9.9

# A closed port answers "refused": the machine is then reachable all the same.
router="$(route -n get default | awk '/gateway:/ {print $2}')"
here="$(ipconfig getifaddr "$(route -n get default | awk '/interface:/ {print $2}')")"
tart exec -i "$vm" /bin/bash -s -- "$router" "$here" <<'GUEST' || stop "The virtual Mac is not isolated, or has no Internet."
PATH="$PATH:/usr/sbin:/sbin"
curl -sSf -m 20 -o /dev/null https://api.github.com/zen || { echo "GitHub does not answer." >&2; exit 1; }
gateway="$(route -n get default | awk '/gateway:/ {print $2}')"
[ $# -eq 2 ] && [ -n "$1" ] && [ -n "$2" ] && [ -n "$gateway" ] || { echo "An address to check is missing." >&2; exit 1; }
reached="$(
  for address in "$@" "$gateway"; do
    for port in 22 80 443 445 11380 11800; do
      { ! nc -vz -G 2 "$address" "$port" 2>&1 | grep -qE "succeeded|refused" || echo "$address:$port"; } &
    done
  done
  wait
)"
[ -z "$reached" ] || { echo "The virtual Mac reaches $reached" >&2; exit 1; }
GUEST
echo "The virtual Mac reaches the Internet, not your network."

# The machine itself refuses a job that is not a release or a run started by hand.
tart exec -i "$vm" /bin/bash -c 'cat > "$HOME/check-job.sh"; chmod 755 "$HOME/check-job.sh"' <<GUEST
#!/bin/bash
if [ "\$GITHUB_REPOSITORY" = "$repo" ]; then
  case "\$GITHUB_EVENT_NAME" in release | workflow_dispatch) exit 0 ;; esac
fi
echo "This machine only builds releases." >&2
exit 1
GUEST

# A name that nobody can guess, used once.
label="nadir-mac-$(openssl rand -hex 8)"
answer="$(gh api -X POST "repos/$repo/actions/runners/generate-jitconfig" \
  -f "name=$label" -F runner_group_id=1 -f "labels[]=$label" --jq '.runner.id, .encoded_jit_config')"
runner_id="${answer%%$'\n'*}"

gh variable set "$variable" --repo "$repo" --body "$label"
announced=yes
echo "Ready for one job. Publish the release, or start the \"Mac app\" workflow by hand."

# Through the input: never in a file of this Mac, nor in the list of its programs.
printf '%s\n' "${answer#*$'\n'}" | tart exec -i "$vm" /bin/bash -lc '
  read -r ACTIONS_RUNNER_INPUT_JITCONFIG
  export ACTIONS_RUNNER_INPUT_JITCONFIG
  export ACTIONS_RUNNER_HOOK_JOB_STARTED="$HOME/check-job.sh"
  cd "$HOME/actions-runner" && exec ./run.sh'
echo "The job is finished: its result is on GitHub."

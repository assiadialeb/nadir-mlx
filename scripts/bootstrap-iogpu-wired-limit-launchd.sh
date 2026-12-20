#!/bin/sh
set -eu
PLIST="/Library/LaunchDaemons/com.vela.iogpu-wired-limit.plist"
if launchctl print system/com.vela.iogpu-wired-limit >/dev/null 2>&1; then
  echo "Already registered in launchd"
else
  launchctl bootstrap system "$PLIST" || launchctl load -w "$PLIST"
fi
launchctl print system/com.vela.iogpu-wired-limit 2>&1 | head -15 || true
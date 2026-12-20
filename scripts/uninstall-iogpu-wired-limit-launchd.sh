#!/bin/sh
# Removes persisted iogpu wired limit and resets to macOS default (0 = auto).
# osascript -e 'do shell script "…/uninstall-iogpu-wired-limit-launchd.sh" with administrator privileges'

set -eu
PLIST="/Library/LaunchDaemons/com.vela.iogpu-wired-limit.plist"

launchctl bootout system "$PLIST" 2>/dev/null || launchctl unload "$PLIST" 2>/dev/null || true
rm -f "$PLIST"
/usr/sbin/sysctl -w iogpu.wired_limit_mb=0
echo "Removed LaunchDaemon; iogpu.wired_limit_mb:"
sysctl iogpu.wired_limit_mb
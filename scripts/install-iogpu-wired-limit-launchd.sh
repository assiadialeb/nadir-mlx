#!/bin/sh
# Installs LaunchDaemon to persist iogpu.wired_limit_mb across reboots.
# Run once with: osascript -e 'do shell script "/Users/aissa/Code/nadir-mlx/scripts/install-iogpu-wired-limit-launchd.sh" with administrator privileges'

set -eu

PLIST="/Library/LaunchDaemons/com.vela.iogpu-wired-limit.plist"

cat >"$PLIST" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.vela.iogpu-wired-limit</string>
  <key>ProgramArguments</key>
  <array>
    <string>/usr/sbin/sysctl</string>
    <string>-w</string>
    <string>iogpu.wired_limit_mb=180000</string>
  </array>
  <key>RunAtLoad</key>
  <true/>
  <key>LaunchOnlyOnce</key>
  <true/>
</dict>
</plist>
EOF

chown root:wheel "$PLIST"
chmod 644 "$PLIST"

# Apply now and register for future boots (macOS 11+).
/usr/sbin/sysctl -w iogpu.wired_limit_mb=180000
launchctl bootstrap system "$PLIST" 2>/dev/null || launchctl load -w "$PLIST" 2>/dev/null || true

echo "Installed $PLIST"
sysctl iogpu.wired_limit_mb
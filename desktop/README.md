# Nadir-MLX for Mac

A small native app around an existing Nadir folder: a menu bar icon, the dashboard in its own window, and a real "Quit".

It needs macOS 14, a Nadir folder that already works (`venv` and requirements installed; no account is needed) and the Xcode command line tools to build it. Xcode itself is not needed.

## Build

```bash
desktop/scripts/build.sh
```

The app is written to `desktop/build/Nadir-MLX.app`. Move it to Applications if you like. It uses the folder it was built from; `Choose Nadir-MLX Folder…` in the menu changes it.

The app is signed for this Mac only. Sharing it with other Macs needs an Apple developer certificate and a bundled Python, which are not part of this version.

## Behaviour

- **Opening the app** starts `manage.py serve`, or connects to a Nadir that already runs, even one started from a terminal.
- **Closing the window** leaves Nadir, the gateway and the models running. The menu bar icon stays.
- **Quit Nadir-MLX** runs `manage.py stop`: the dashboard, the gateway and every model server stop, including those started from a terminal. The app asks first if a client is connected to a model server.
- **Always on** servers that were running start again with the next launch.
- **Logging out or shutting down** the Mac stops Nadir without a question.
- **Links to other sites** open in the default browser.
- **Theme:** the window takes the theme chosen in the dashboard (Light, Dark or System).
- **Models folder:** `Choose…` in the settings page opens the macOS folder picker.

The port and the address come from `.env` (`DJANGO_HTTP_PORT`, `DJANGO_BIND_HOST`), then from the settings page. The app reads no other value of that file.

The log is `~/Library/Logs/Nadir/nadir.log`; the previous run is `nadir.previous.log`. A Nadir started from a terminal logs in that terminal.

## No account

A Nadir started by the app opens without a sign-in page, in the app and with `Open in Browser`.

- **How:** the app creates a secret each time it starts Nadir and gives it only the SHA-256. It exchanges the secret for a link that works once, within 30 seconds. A new start ends the former sessions.
- **Where the secret is:** in `~/Library/Application Support/Nadir/session-secret`, readable only by your macOS user, and deleted by `Quit Nadir-MLX`. The app needs it again after a forced quit.
- **Other users of the Mac** see the sign-in page.
- **An account is still needed** for a Nadir started from a terminal, for one whose dashboard listens on a network address (`DJANGO_BIND_HOST`), and for the Django admin.

Opening the gateway to the network does not open the dashboard: the gateway has its own API key.

## Test

```bash
swift test --package-path desktop
```

These tests are not part of the CI, which runs on Linux.

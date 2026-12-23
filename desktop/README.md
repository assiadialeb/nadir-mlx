# Nadir-MLX for Mac

A small native app: a menu bar icon, the dashboard in its own window, and a real "Quit". It comes in two forms:

| | Standalone | Around a Nadir folder |
|---|---|---|
| For | using Nadir | developing Nadir |
| Contains | Python, Nadir and its packages | only the window |
| Needs | macOS 15, Apple Silicon | macOS 14, a Nadir folder with its `venv` |
| Size | about 1.6 GB, 540 MB compressed | about 4 MB |
| Updates | from the app | with the folder |

Building either one needs the Xcode command line tools. Xcode itself is not needed.

## Build

```bash
desktop/scripts/build.sh --standalone
```

```bash
desktop/scripts/build.sh
```

The app is written to `desktop/build/Nadir-MLX.app`. Move it to Applications if you like. The second form uses the folder it was built from.

The first standalone build downloads Python and the packages; the next ones reuse them until the requirements change. The build stops if a package does not load, or needs a macOS after 15.

The app is not signed with an Apple developer certificate: on another Mac, macOS asks for a confirmation the first time.

## Release

Publish the release **without making it the latest**:

```bash
gh release create v0.6.0 --latest=false --title v0.6.0 --notes-file notes.md
```

On the GitHub site, untick **Set as the latest release** before you publish.

Publishing builds `Nadir-MLX-<version>.dmg` on a Mac runner and attaches it with its SHA-256. The version comes from the tag: `v0.6.0` gives 0.6.0. Once all the files are there, the workflow makes the release the latest: the download links and the installed apps then find it. A pre-release, or a version older than the latest, never becomes the latest.

When a Swift test or the build fails, nothing is attached and the former release stays the latest.

**If the box stayed ticked,** the check of the installed apps fails until the files are attached. Give the place back to the former release: `gh release edit v0.5.0 --latest`.

- **To try without a release:** run the "Mac app" workflow by hand on GitHub; the file stays with the run for 5 days.
- **On this Mac:** `desktop/scripts/make-dmg.sh 0.5.0` writes it to `desktop/build`.
- **On a clean virtual Mac, for one release:** see [below](#build-on-a-virtual-mac).
- **When GitHub has no Mac runner:** the job stops after 15 minutes without starting. Run it again later, or build and attach the file from this Mac, with the [GitHub CLI](https://cli.github.com) signed in:

  ```bash
  desktop/scripts/publish-dmg.sh v0.6.0
  ```

  It takes the code of the tag on GitHub, not the files of this folder, and runs the Swift tests first. It makes the release the latest at the end, like the workflow. It never replaces a file already attached. `--dry-run` does everything except attaching.

### Build on a virtual Mac

GitHub sometimes has no Mac runner for hours. This command makes a virtual Mac on yours with [Tart](https://github.com/openai/tart), gives it one job, then deletes it. Nothing runs the rest of the time.

**Once:**

1. On GitHub, open **Settings > Actions > General**. Under **Approval for running fork pull request workflows from contributors**, choose **Require approval for all external contributors**. The command stops without it.
2. Install Tart. It needs macOS 26 or later:

   ```bash
   brew install openai/tools/tart
   ```

3. Let its network part, Softnet, create the network of the virtual Mac. It starts as root, then gives up that right. Do it again after each update of Softnet:

   ```bash
   sudo chown root "$(realpath "$(which softnet)")" && sudo chmod u+s "$(realpath "$(which softnet)")"
   ```

The first run downloads macOS 26 with the Swift tools: about 27 GB, and up to 50 GB on the disk. To get that space back, delete the image with `tart delete` and the name given by `tart list --source oci`.

**At each release,** write the notes in a file, then:

```bash
desktop/scripts/release-runner.sh v0.6.0 notes.md
```

It shows the last change on `main` and asks before going on. Then it starts the virtual Mac, publishes the release from that change, deletes the virtual Mac after the build, and waits until the release has all its files. If the virtual Mac does not start, nothing is published.

**To try without a release,** start it without a tag. At "Ready for one job", run the "Mac app" workflow by hand on GitHub.

The virtual Mac runs the Swift tests and builds the `.dmg`. The rest does not change: GitHub attaches the file, signs the update and makes the release the latest.

**To go back to GitHub,** do nothing: the workflow uses the virtual Mac only while the command runs. If the command was killed, delete the variable `MAC_DMG_RUNNER` in **Settings > Secrets and variables > Actions**, then the virtual Mac with `tart delete nadir-release-runner`.

What protects your Mac and your network:

- The virtual Mac has no folder of your Mac, and cannot reach your Mac nor your network. The command checks it each time, and stops if it can.
- It refuses the jobs of pull requests and pushes. Its name on GitHub is random and used once.
- The key that connects it to GitHub works for one job. It is never written on your Mac.

## Updates

The standalone app updates itself with [Sparkle](https://sparkle-project.org). It reads `appcast.xml` from the latest release: version, notes, address of the `.dmg` and its signature. It refuses a file that is not signed with the update key, and keeps the installed version when anything fails. An Apple certificate is not needed.

**Once, before the first release with updates:**

```bash
desktop/scripts/create-update-key.sh
```

It creates the key in the Keychain of this Mac, gives it to GitHub as the secret `NADIR_UPDATE_KEY`, and writes the public key to `desktop/update-public-key.txt`, to commit. Without that file, the app is built without updates.

**Keep a copy of the private key in a password manager.** If it is lost, the installed apps refuse every later version: each user has to replace the app by hand.

**At each release,** the workflow or `publish-dmg.sh` signs the `.dmg`, attaches `appcast.xml`, then makes the release the latest. The notes shown in the app are those of the release at that moment. A pre-release is never offered. Until the release is the latest, the installed apps read the file of the former one.

Before an update that changes the database, `manage.py serve` copies it to `db.sqlite3.before-update`. Only the last copy is kept.

## Data of the standalone app

Nothing is written inside the app: replacing it with a newer one keeps everything.

| What | Where |
|---|---|
| Database and its copy before the last update, settings, logs of the models, optional `.env` | `~/Library/Application Support/Nadir` |
| Models | `~/Nadir/Models`, or the folder chosen in the settings page |
| API keys | macOS Keychain |
| Log of the app | `~/Library/Logs/Nadir` |
| Cache of Python, made again when missing | `~/Library/Caches/Nadir` |

The data of an existing Nadir folder is not imported. To use that folder as it is, choose it with `Choose Nadir-MLX Folder…`; `Use Built-in Nadir-MLX` goes back.

Some audio formats (AAC, for example) need `ffmpeg`, which is not included: `brew install ffmpeg`. Test, documentation and benchmark packages are not included either.

The app holds two versions of MLX. On macOS 26 and later it uses the one that knows the neural accelerators of recent Macs: on an M5 Ultra, it reads a prompt about four times faster.

## Menu of the icon

| Entry | What it does |
|---|---|
| State, memory used by the models | Green when your apps can use Nadir-MLX |
| Start Nadir-MLX | Only when it is stopped or has a problem |
| A switch for each model | Turns it on or off, like on the Models page. Turning it off asks first |
| Show All Models | Only with more than 10 models: opens the Models page |
| Open Nadir-MLX (⌘O) | Opens the window |
| Copy Address for Apps | Copies the address to enter in your apps |
| Settings… (⌘,) | Opens the settings page. Also in the menu of the window |
| Open at Login | Off by default. Becomes "Allow Opening at Login…" when macOS needs your permission, and opens System Settings. Also in the menu of the window |
| Show Logs | Opens the log of the app |
| Choose Nadir-MLX Folder… | Uses the Nadir of another folder, for developers |
| Use Built-in Nadir-MLX | Only when another folder is used |
| Check for Updates… | Standalone app only. Becomes "Update to …" when a new version waits |
| Quit Nadir-MLX (⌘Q) | Stops everything |

The models and the address only show for a Nadir started by the app: another one does not know its secret.

The menus of the window also have **View > Show or Hide Sidebar** (⌃⌘S) and **Help > Nadir-MLX Documentation**.

## Open at login

With **Open at Login**, macOS opens Nadir-MLX when your session opens, not before. Only the icon appears: no window and no question. The gateway starts, models set to **Always on** that were running come back, and the others wake up at the first request.

macOS keeps the choice, and you can also change it in **System Settings > General > Login Items**. When the start fails, the icon becomes a warning triangle.

## Behaviour

- **Opening the app** starts `manage.py serve`, or connects to a Nadir that already runs, even one started from a terminal.
- **The window follows the menu:** the Models page shows within two seconds what changed elsewhere, a model that falls asleep included.
- **Closing the window** leaves Nadir, the gateway and the models running. The menu bar icon stays.
- **Quit Nadir-MLX** runs `manage.py stop`: the dashboard, the gateway and every model server stop, including those started from a terminal. The app asks first if a client is connected to a model server.
- **Always on** servers that were running start again with the next launch.
- **Logging out or shutting down** the Mac stops Nadir without a question.
- **Links to other sites** open in the default browser.
- **Theme:** the window takes the theme chosen in the dashboard (Light, Dark or System).
- **Models folder:** `Choose…` in the settings page opens the macOS folder picker.

The port and the address come from the `.env` of the data folder (`DJANGO_HTTP_PORT`, `DJANGO_BIND_HOST`), then from the settings page. The app reads no other value of that file.

The log is `~/Library/Logs/Nadir/nadir.log`; the previous run is `nadir.previous.log`. A Nadir started from a terminal logs in that terminal.

## No account

A Nadir started by the app opens without a sign-in page.

- **How:** the app creates a secret each time it starts Nadir and gives it only the SHA-256. It exchanges the secret for a link that works once, within 30 seconds. A new start ends the former sessions.
- **Where the secret is:** in `~/Library/Application Support/Nadir/session-secret`, readable only by your macOS user, and deleted by `Quit Nadir-MLX`. The app needs it again after a forced quit.
- **Other users of the Mac** see the sign-in page.
- **An account is still needed** for a Nadir started from a terminal, for one whose dashboard listens on a network address (`DJANGO_BIND_HOST`), and for the Django admin.

Opening the gateway to the network does not open the dashboard: the gateway has its own API key.

## Test

```bash
swift test --package-path desktop
```

The CI runs these tests on a Mac when a file of this folder changes.

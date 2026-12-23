# Installation

Nadir-MLX is an app for Mac. It contains everything it needs: no terminal, no account and no configuration file.

To contribute to Nadir, or to run it on a Mac without a screen, see [From source](from-source.md).

## What you need

- A Mac with Apple Silicon (M1 or later)
- macOS 15 or later
- About 2 GB for the app, and from 2 to more than 50 GB for each model

## Install

1. Download `Nadir-MLX-<version>.dmg` from the [latest release](https://github.com/assiadialeb/nadir-mlx/releases/latest).
2. Open it, and drag **Nadir-MLX** to **Applications**.
3. Open Nadir-MLX from Applications. An icon appears in the menu bar, and the window opens.

### If macOS does not open the app

The app is not signed by Apple yet, so macOS stops it the first time. Only do this for a file that comes from the release page above.

1. In the message of macOS, click **Done**. Do not move the app to the Bin.
2. Open **System Settings > Privacy & Security**, and scroll down to **Security**.
3. Next to the message about Nadir-MLX, click **Open Anyway**, and confirm.

macOS asks once for each version.

??? note "Check the downloaded file"
    Each release also has a `.sha256` file. With both files in Downloads:

    ```bash
    cd ~/Downloads && shasum -a 256 -c Nadir-MLX-*.dmg.sha256
    ```

## Your first model

The first page offers three models: to chat, to turn speech into text, and to create images. Click **Get**: the model starts by itself when it is downloaded.

To see all the models that suit your Mac, open **Discover**.

## Use it in your apps

Your apps talk to Nadir-MLX as they would to OpenAI:

- **Address:** `http://127.0.0.1:11380/v1`. **Copy Address** is at the bottom of the window, and in the menu of the icon.
- **Model:** the name shown in the details of the model, on the **Models** page.
- **API key:** none is needed on this Mac, unless you create one in **Settings**. If your app insists, write anything.

See the [Integration recipes](usage/integration-recipes.md) for Open WebUI, Continue, Claude Code and others.

## Close or quit

Closing the window leaves the models running for your apps. **Quit Nadir-MLX**, in the menu of the icon, stops everything.

## Update

Quit Nadir-MLX, download the new version, and replace the app in Applications. Your models and settings stay: nothing is stored inside the app.

## Uninstall

1. Quit Nadir-MLX, and move the app to the Bin.
2. To remove your data too, delete these folders. In the Finder, use **Go > Go to Folder**.

| What | Where |
|---|---|
| Models | `~/Nadir/Models`, or the folder chosen in Settings |
| Settings, results and logs of the models | `~/Library/Application Support/Nadir` |
| Log and cache of the app | `~/Library/Logs/Nadir` and `~/Library/Caches/Nadir` |

The API keys are in the **Keychain Access** app, under "Nadir MLX".

## Optional

Some audio formats, such as M4A, AAC and WebM, need `ffmpeg`. With [Homebrew](https://brew.sh): `brew install ffmpeg`.

## Next steps

- [Configuration](configuration.md): the Settings page
- [Troubleshooting](troubleshooting.md)

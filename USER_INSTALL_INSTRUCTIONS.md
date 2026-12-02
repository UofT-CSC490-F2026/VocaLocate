# User installation and usage

VocaLocate runs locally from a source checkout. Manual installation is highly recommended; the automated installers are pilots. The final pretrained model files are published together as [`VocaLocate-models-v1.zip`](https://github.com/UofT-CSC490-F2026/VocaLocate/releases/download/models-v1/VocaLocate-models-v1.zip) on the [`models-v1` release](https://github.com/UofT-CSC490-F2026/VocaLocate/releases/tag/models-v1); no Modal or AWS access is needed. The [synthetic demonstration](#synthetic-demonstration) works without them.

## Prerequisites

Install Git and Python 3.11 or newer (Python 3.12 is a practical choice on macOS), and allow disk space and internet access for dependencies and model downloads. Chrome or Edge supports app-window mode; the launcher falls back to the default browser. A microphone is optional for uploaded audio or text search. From a terminal:

```bash
git clone https://github.com/UofT-CSC490-F2026/VocaLocate.git
cd VocaLocate
python3 --version
```

Use an existing clean checkout if you have one. If `python3` is older than 3.11, use the path to an installed supported interpreter instead. Commands below are run from the repository root unless stated otherwise.

## Pretrained model files

Download **[`VocaLocate-models-v1.zip`](https://github.com/UofT-CSC490-F2026/VocaLocate/releases/download/models-v1/VocaLocate-models-v1.zip)** (18 MB) from the [`models-v1` release](https://github.com/UofT-CSC490-F2026/VocaLocate/releases/tag/models-v1). It holds the selected application checkpoint and its matching configuration. The [synthetic demonstration](#synthetic-demonstration) does not need it.

The ZIP contains:

```text
VocaLocate-models-v1.zip
└── VocaLocate-models/
    ├── shared.pt
    ├── fusion.json
    ├── manifest.json
    ├── model_card.json
    └── README.md
```

1. Download the ZIP from the release page and extract it. Put the extracted `VocaLocate-models` folder in your Downloads folder (`~/Downloads/` on macOS, `$HOME\Downloads\` on Windows). If your extraction tool creates an extra enclosing folder, move the inner folder containing `shared.pt` to that location. The commands below assume this path.
2. Verify the checkpoint hash before importing the folder:

   ```bash
   shasum -a 256 "$HOME/Downloads/VocaLocate-models/shared.pt"
   ```

   On Windows (PowerShell):

   ```powershell
   (Get-FileHash "$HOME\Downloads\VocaLocate-models\shared.pt" -Algorithm SHA256).Hash
   ```

   It must match the VimSketch shared MobileNetV3 seed-492 checkpoint:

   ```text
   5b29595b9fe136a29cd85b88b06797ed9c5a5a640b358c105f480e9ae278a3ce
   ```

   Stop if it does not match.
3. After installing the packages in [manual setup](#approach-1-manual-installation-highly-recommended), verify the extracted release:

   ```bash
   vocalocate-demo release "$HOME/Downloads/VocaLocate-models"
   ```

   Confirm that `manifest.json` is present: the command also accepts folders without one. When present, it checks the recognized model checkpoints and `fusion.json` against the manifest and exits non-zero on a mismatch. It does not check `model_card.json` or the package README. Do not edit the model files after verification. Import this extracted folder during onboarding, or provide it to the installer with `--models`.

`fusion.json` sets α to 0.50 and is bound to this `shared.pt` by hash, so it is rejected next to any other checkpoint; `model_card.json` records model provenance. CLAP is a separate pretrained dependency and may download assets on first use. Optional LLM text refinement can send text to an external service depending on configuration; this is distinct from audio upload.

<details>
<summary>Maintainer: prepare a candidate model bundle</summary>

For release preparation only, with an authorized Modal CLI and project environment, retrieve the checkpoint to a new folder, verify its hash, then generate and verify a manifest. The published `models-v1` bundle was made this way (with `fusion.json` written by `release.write_fusion`, which binds the checkpoint hash, before the manifest) plus a package README. Redistribution: the training data, VimSketch, is CC BY 4.0 and the EfficientAT initialisation is MIT; both are credited in the bundle README. Do not commit the weights to Git by default. Users obtain the completed ZIP from the release page and do not need Modal access.

```bash
MODEL_DIR="$HOME/Downloads/VocaLocate-models"
mkdir -p "$MODEL_DIR"
modal volume get vocalocate-vim /models/vimsketch/recipe-492/shared.pt "$MODEL_DIR/shared.pt"
shasum -a 256 "$MODEL_DIR/shared.pt"
# Stop unless the hash matches the expected value above.
cp demo/results/promotion/fusion.json "$MODEL_DIR/"
cp demo/results/promotion/model_card.json "$MODEL_DIR/"
vocalocate-demo release "$MODEL_DIR" --write --source vimsketch
vocalocate-demo release "$MODEL_DIR"
```

If adding the matching checkpoint hash binding to the release copy of `fusion.json`, do so before generating the manifest. Do not modify a published bundle after generating it.
</details>

## Approach 1: manual installation (highly recommended)

### macOS

With a supported `python3`, first download and extract the [release ZIP](#pretrained-model-files):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ./pipeline -e './demo[text]'
vocalocate-demo release "$HOME/Downloads/VocaLocate-models"
vocalocate
```

On first launch, import the model folder and add a local sound folder. For isolated development state, use `vocalocate --home "$HOME/.vocalocate-dev"`. See [troubleshooting](#troubleshooting) for the matching log path.

### Windows

Run in **PowerShell** from the repository root. Use the `py` launcher to pick Python 3.11+ explicitly, because `python` on the PATH may be an older version. First download, extract and check the hash of the [release ZIP](#pretrained-model-files):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ./pipeline -e "./demo[text]"
vocalocate-demo release "$HOME\Downloads\VocaLocate-models"
vocalocate
```

If activation is blocked, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in the same window first. In a new terminal, activate the environment again before running `vocalocate`. On first launch, click **Import models…**, choose the extracted `VocaLocate-models` folder, then add a local sound folder. For isolated development state, use `vocalocate --home "$HOME\.vocalocate-dev"`. Verified on Windows 11 with Python 3.12 from a fresh clone (CPU PyTorch).

## Approach 2: automated installation (pilot)

### macOS

The script creates a per-user launcher and virtual environment; it is not a signed or notarized standalone installer. First download, extract and check the hash of the [release ZIP](#pretrained-model-files), then run:

```bash
bash demo/scripts/install_macos.sh --models "$HOME/Downloads/VocaLocate-models"
open "$HOME/Applications/VocaLocate.app"
```

Omit `--models` to import later. Without `--wheels`, the installer builds wheels from this checkout. It needs Python 3.11+ already installed, uses `--system-site-packages`, and may download PyTorch. Rerunning upgrades the normal installation in place. `--python /path/to/python3` selects an interpreter. Autostart is optional and off by default.

### Windows

The pilot [PowerShell script](demo/scripts/install_windows.ps1) installs from prebuilt wheels into `%LOCALAPPDATA%\VocaLocate\venv` and adds a Start-menu shortcut. It does not build the wheels itself, so build both first. From the repository root in PowerShell, after downloading and checking the [release ZIP](#pretrained-model-files):

```powershell
py -3.12 -m pip wheel --no-deps ./pipeline ./demo -w wheels
powershell -ExecutionPolicy Bypass -File demo\scripts\install_windows.ps1 -Wheels wheels -Python (py -3.12 -c "import sys; print(sys.executable)") -Models "$HOME\Downloads\VocaLocate-models"
```

Then start **VocaLocate** from the Start menu. Without `-Python` the script uses `python` from the PATH if it is 3.11 or newer, else `py -3`. Before writing anything it stops with a clear error if either wheel is missing or that Python is older than 3.11, and it also stops if creating the venv or a pip install fails. Omit `-Models` to import later; `-Autostart` starts the backend at sign-in. The script uses `--system-site-packages`, so PyTorch is reused from that Python if already installed and downloaded otherwise.

## First search

1. Import the verified model folder unless the installer already imported it. Add a local SFX folder and wait for indexing; text embeddings can warm in the background.
2. For a small example, the repository contains `a5/a5-part-5-clap-cache-bug/sample-ref-sfx-and-vocal-im/reference-sfx/` and a church-bell imitation in the sibling `vocal-imitation/` folder. These samples were also used in the A5 CLAP cache bug demonstration, which explains their location. The demo describes the reference sounds as VimSketch samples; the source and attribution for each individual file still need confirmation before redistribution. On macOS, reveal them with:

   ```bash
   SAMPLES="$PWD/a5/a5-part-5-clap-cache-bug/sample-ref-sfx-and-vocal-im"
   open "$SAMPLES"
   ```

   On Windows: `explorer a5\a5-part-5-clap-cache-bug\sample-ref-sfx-and-vocal-im`.

3. Add `reference-sfx` as a library, then upload the church-bell imitation. Optionally add `church bell` as a text hint. Preview results; no particular rank is guaranteed. Try the text-only field independently.

Press Space to start and stop recording, or use **Load an audio file** or drop a file. Recording stops at 20 seconds; uploads are limited to 25 MB and shortened to 20 seconds. Matching uses the first 10 seconds of cleaned audio. Use arrow keys and Enter to preview, or show a result in its folder. Settings let you change models; libraries can be rescanned and restored after restart. The library indexes WAV, FLAC, AIFF, OGG and MP3 files, skipping silent, unreadable and very short files.

## Troubleshooting

- On macOS check `tail -f "$HOME/Library/Application Support/VocaLocate/logs/server.log"`. With `--home "$HOME/.vocalocate-dev"`, use `tail -f "$HOME/.vocalocate-dev/logs/server.log"` instead. Ctrl+C stops `tail`, not indexing.
- On Windows check `Get-Content "$env:LOCALAPPDATA\VocaLocate\logs\server.log" -Wait -Tail 80` (with `--home`, use that folder's `logs\server.log`).
- If recording fails, check System Settings → Privacy & Security → Microphone and the system default input; permission may be attributed to Chrome or Edge. On Windows, check Settings → Privacy & security → Microphone and allow desktop apps and the browser. Uploading audio does not require microphone permission.
- Allow time for model loading and full indexing. Preprocessing completion alone does not mean embeddings are complete. Start with a small folder.
- A separate checkout does not isolate the running server or saved data. Use `--home` or the isolated test below to investigate stale state.

## Synthetic demonstration

This smoke test trains tiny models and makes synthetic sounds; it does not use the selected pretrained model. It avoids research dataset and weight downloads, but installing dependencies may need internet access.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ./pipeline -e ./demo
cd demo
vocalocate-demo -v run --small
vocalocate-demo app --workdir demo_out
```

Open the printed address (normally http://127.0.0.1:8765), choose **Demo imitations**, and press Ctrl+C in the server terminal to stop it.

<details>
<summary>macOS: isolated installer regression test</summary>

Run from the existing checkout root in one terminal. Record the path printed for `TEST_ROOT` if using another terminal. This keeps test app data and launcher separate from the usual installation. If testing latest main, switch and fast-forward only with a clean checkout.

```bash
git branch --show-current
git rev-parse HEAD
git status --short
python3 --version
sw_vers
TEST_ROOT=$(mktemp -d "$HOME/vocalocate-install-test.XXXXXX")
echo "$TEST_ROOT"
VOCALOCATE_HOME="$TEST_ROOT/data" \
VOCALOCATE_APPS_DIR="$TEST_ROOT/Applications" \
bash demo/scripts/install_macos.sh
# Alternatively add --models "$HOME/Downloads/VocaLocate-models" to the command.
open "$TEST_ROOT/Applications/VocaLocate.app"
# If launch fails, invoke the launcher directly:
"$TEST_ROOT/Applications/VocaLocate.app/Contents/MacOS/VocaLocate"
```

Run the direct launcher only if needed. Monitor after launch:

```bash
tail -n 80 "$TEST_ROOT/data/logs/server.log"
tail -f "$TEST_ROOT/data/logs/server.log"
```

Record the commit, macOS and Python versions, outcome and warnings. Check installation and Finder launch, permissions, fresh onboarding, model import, library indexing, microphone denial and grant, audio upload, all three search modes, preview and reveal, rescan, and restored cached libraries after reopening. Wait for full indexing, not just preprocessing.

Close the test app and its test browser instance. Inspect the PID before terminating it; do not kill an unrelated process. If server information is missing or stale, skip the kill and verify that no isolated backend remains before deletion.

```bash
if [ -f "$TEST_ROOT/data/server.json" ]; then
  TEST_PID=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["pid"])' "$TEST_ROOT/data/server.json")
  ps -p "$TEST_PID" -o pid=,command=
fi
```

Only if the displayed process is the isolated test backend, run `kill "$TEST_PID"` and confirm it exited. After all isolated processes stop:

```bash
if [ -n "${TEST_ROOT:-}" ] && [ -d "$TEST_ROOT" ]; then
  case "$TEST_ROOT" in
    "$HOME"/vocalocate-install-test.*) rm -rf -- "$TEST_ROOT" ;;
    *) echo "Refusing to delete unexpected path: $TEST_ROOT" ;;
  esac
fi
unset TEST_ROOT TEST_PID
```

This does not reset macOS-wide permissions, shared Python packages or model caches; a fresh account or device is a stronger test. A locally generated launcher does not test quarantine on a downloaded artifact. There is no dedicated uninstall command; this cleanup applies only to the isolated test.
</details>

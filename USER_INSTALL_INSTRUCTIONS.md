# User installation and usage

VocaLocate runs locally from a source checkout. Manual installation is highly recommended; the automated installers are pilots. The final pretrained model bundle is not yet confirmed to be publicly available, so a new user may need to use the [synthetic demonstration](#synthetic-demonstration) until it is published.

## Prerequisites

Install Git and Python 3.11 or newer (Python 3.12 is a practical choice on macOS), and allow disk space and internet access for dependencies and model downloads. Chrome or Edge supports app-window mode; the launcher falls back to the default browser. A microphone is optional for uploaded audio or text search. From a terminal:

```bash
git clone https://github.com/UofT-CSC490-F2026/VocaLocate.git
cd VocaLocate
python3 --version
```

Use an existing clean checkout if you have one. If `python3` is older than 3.11, use the path to an installed supported interpreter instead. Commands below are run from the repository root unless stated otherwise.

## Pretrained model files

The intended release contains `shared.pt` (VimSketch shared MobileNetV3, seed 492), `fusion.json`, `manifest.json`, and `model_card.json` in a single `VocaLocate-models/` folder. The committed [fusion configuration](demo/results/promotion/fusion.json) sets α to 0.50 and is an older configuration without a checkpoint hash binding. The [model card](demo/results/promotion/model_card.json) records provenance. The expected SHA-256 of `shared.pt` is:

```text
5b29595b9fe136a29cd85b88b06797ed9c5a5a640b358c105f480e9ae278a3ce
```

**Distribution blocker:** A stable public model ZIP and download URL have not been verified. The checkpoint is documented in the [fusion reproduction guide](demo/results/fusion_calibration_qvim/README.md#prepare-audio-and-models-for-scoring) as a Modal artifact; access has not been verified here. Ordinary users should not need cloud credentials. Once an authorized bundle is published, extract its `VocaLocate-models/` folder to `~/Downloads/` on macOS and verify it as shown below. Do not use an untrusted checkpoint. CLAP is a separate pretrained dependency and may download assets on first use. Optional LLM text refinement can send text to an external service depending on configuration; this is distinct from audio upload.

After installing the packages below, verify an obtained bundle on macOS:

```bash
shasum -a 256 "$HOME/Downloads/VocaLocate-models/shared.pt"
vocalocate-demo release "$HOME/Downloads/VocaLocate-models"
```

Compare the hash with the value above; stop on mismatch. The release command checks a manifest if present. The expected release should include one.

<details>
<summary>Maintainer: prepare a candidate model bundle</summary>

With an authorized Modal CLI and project environment, retrieve the checkpoint to a new folder, verify its hash, then generate and verify a manifest. These commands have not been verified against the remote artifact in this documentation update. Check redistribution permissions before publishing a versioned ZIP with the four files; do not commit the weights to Git by default.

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

With a supported `python3` and a verified model folder available:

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

Manual installation from source is available in principle. Windows-specific environment, activation, dependency and launch commands still need to be supplied and tested by Tanay.

## Approach 2: automated installation (pilot)

### macOS

The script creates a per-user launcher and virtual environment; it is not a signed or notarized standalone installer. With a verified model folder:

```bash
bash demo/scripts/install_macos.sh --models "$HOME/Downloads/VocaLocate-models"
open "$HOME/Applications/VocaLocate.app"
```

Omit `--models` to import later. Without `--wheels`, the installer builds wheels from this checkout. It needs Python 3.11+ already installed, uses `--system-site-packages`, and may download PyTorch. Rerunning upgrades the normal installation in place. `--python /path/to/python3` selects an interpreter. Autostart is optional and off by default.

### Windows

The pilot [PowerShell script](demo/scripts/install_windows.ps1) requires `-Wheels` pointing to a directory containing both project wheels; it also accepts `-Models`, `-Python` and `-Autostart`. Its full prerequisites and real-device behavior still need Windows verification by Tanay.

## First search

1. Import the verified model folder unless the installer already imported it. Add a local SFX folder and wait for indexing; text embeddings can warm in the background.
2. For a small example, the repository contains `a5/a5-part-5-clap-cache-bug/sample-ref-sfx-and-vocal-im/reference-sfx/` and a church-bell imitation in the sibling `vocal-imitation/` folder. Confirm sample permissions before redistributing them. On macOS, reveal them with:

   ```bash
   SAMPLES="$PWD/a5/a5-part-5-clap-cache-bug/sample-ref-sfx-and-vocal-im"
   open "$SAMPLES"
   ```

3. Add `reference-sfx` as a library, then upload the church-bell imitation. Optionally add `church bell` as a text hint. Preview results; no particular rank is guaranteed. Try the text-only field independently.

Press Space to start and stop recording, or use **Load an audio file** or drop a file. Recording stops at 20 seconds; uploads are limited to 25 MB and shortened to 20 seconds. Matching uses the first 10 seconds of cleaned audio. Use arrow keys and Enter to preview, or show a result in its folder. Settings let you change models; libraries can be rescanned and restored after restart. The library indexes WAV, FLAC, AIFF, OGG and MP3 files, skipping silent, unreadable and very short files.

## Troubleshooting

- On macOS check `tail -f "$HOME/Library/Application Support/VocaLocate/logs/server.log"`. With `--home "$HOME/.vocalocate-dev"`, use `tail -f "$HOME/.vocalocate-dev/logs/server.log"` instead. Ctrl+C stops `tail`, not indexing.
- If recording fails, check System Settings → Privacy & Security → Microphone and the system default input; permission may be attributed to Chrome or Edge. Uploading audio does not require microphone permission.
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

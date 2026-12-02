#!/bin/bash
# Install VocaLocate for the current macOS user (the macOS counterpart of install_windows.ps1).
#
#   bash install_macos.sh [--wheels <dir with the two .whl>] [--models <dir>] [--python <python3.11+>] [--autostart]
#
# Creates ~/Library/Application Support/VocaLocate/venv (reusing the base Python's packages, e.g. torch,
# via --system-site-packages), installs the vocalocate-pipeline and vocalocate-demo wheels, optionally
# imports trained models (*.pt + fusion.json, e.g. a run's lake/models/vis), adds VocaLocate.app to
# ~/Applications (so it opens from Launchpad, Spotlight or the Dock) and, with --autostart, starts the
# background server at login through a LaunchAgent. Re-running it upgrades in place.
#
# Without --wheels it builds the two wheels from the repo checkout this script sits in.
# Needs Python 3.11 or newer (macOS's own /usr/bin/python3 is too old: install one from python.org or
# with `brew install python@3.12`). Written for the bash 3.2 that ships with macOS.
set -euo pipefail

usage() { sed -n '2,/^set -euo/p' "$0" | sed -e '$d' -e 's/^# \{0,1\}//'; exit "${1:-0}"; }

WHEELS=""; MODELS=""; PYTHON=""; AUTOSTART=0
while [ $# -gt 0 ]; do
    case "$1" in
        --wheels) WHEELS="${2:?--wheels needs a folder}"; shift 2 ;;
        --models) MODELS="${2:?--models needs a folder}"; shift 2 ;;
        --python) PYTHON="${2:?--python needs a path}"; shift 2 ;;
        --autostart) AUTOSTART=1; shift ;;
        -h|--help) usage 0 ;;
        *) echo "unknown option: $1" >&2; usage 2 ;;
    esac
done

die() { echo "error: $*" >&2; exit 1; }

# The installer writes macOS paths (~/Library, ~/Applications). VOCALOCATE_INSTALL_ANY_OS=1 lets the
# test suite run it elsewhere against a throwaway HOME.
if [ "$(uname -s)" != "Darwin" ] && [ "${VOCALOCATE_INSTALL_ANY_OS:-0}" != "1" ]; then
    die "this installer is for macOS; on Windows use install_windows.ps1, elsewhere see demo/README.md"
fi

HOME_DIR="${VOCALOCATE_HOME:-$HOME/Library/Application Support/VocaLocate}"
VENV="$HOME_DIR/venv"
APPS_DIR="${VOCALOCATE_APPS_DIR:-$HOME/Applications}"
AGENTS_DIR="${VOCALOCATE_AGENTS_DIR:-$HOME/Library/LaunchAgents}"
LABEL="org.vocalocate.server"

# -- Python 3.11+ ----------------------------------------------------------------------------------
version_ok() { "$1" -c 'import sys; raise SystemExit(sys.version_info < (3, 11))' 2>/dev/null; }
if [ -z "$PYTHON" ]; then
    for cand in python3.13 python3.12 python3.11 python3; do
        if command -v "$cand" >/dev/null 2>&1 && version_ok "$(command -v "$cand")"; then
            PYTHON="$(command -v "$cand")"; break
        fi
    done
    [ -n "$PYTHON" ] || die "Python 3.11 or newer was not found. Install it from https://www.python.org/downloads/macos/ or with 'brew install python@3.12', then re-run (or pass --python /path/to/python3)."
fi
version_ok "$PYTHON" || die "$PYTHON is not Python 3.11 or newer"
if [ "$(uname -m)" = "x86_64" ] && [ "$(uname -s)" = "Darwin" ]; then
    echo "note: on Intel Macs PyTorch ships wheels only up to 2.2 and Python 3.12; if the install fails, pass --python with a Python 3.11 or 3.12." >&2
fi

mkdir -p "$HOME_DIR"
if [ ! -x "$VENV/bin/python" ]; then
    "$PYTHON" -m venv --system-site-packages "$VENV"
fi
PY="$VENV/bin/python"

# -- the two wheels --------------------------------------------------------------------------------
BUILT=""
cleanup() { if [ -n "$BUILT" ]; then rm -rf "$BUILT"; fi; }
trap cleanup EXIT
if [ -z "$WHEELS" ]; then
    ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
    [ -f "$ROOT/pipeline/pyproject.toml" ] && [ -f "$ROOT/demo/pyproject.toml" ] \
        || die "no --wheels given and $ROOT is not a VocaLocate checkout"
    BUILT="$(mktemp -d)"
    echo "Building the wheels from $ROOT ..."
    "$PY" -m pip wheel -q --disable-pip-version-check --no-deps -w "$BUILT" "$ROOT/pipeline" "$ROOT/demo"
    WHEELS="$BUILT"
fi
first() { for f in "$@"; do if [ -f "$f" ]; then echo "$f"; return 0; fi; done; return 0; }
PIPELINE_WHL="$(first "$WHEELS"/vocalocate_pipeline-*.whl)"
DEMO_WHL="$(first "$WHEELS"/vocalocate_demo-*.whl)"
[ -n "$PIPELINE_WHL" ] || die "no vocalocate_pipeline-*.whl in $WHEELS"
[ -n "$DEMO_WHL" ] || die "no vocalocate_demo-*.whl in $WHEELS"

echo "Installing VocaLocate into $VENV (the first time downloads PyTorch, which takes a few minutes) ..."
"$PY" -m pip install -q --disable-pip-version-check --force-reinstall --no-deps "$PIPELINE_WHL" "$DEMO_WHL"
"$PY" -m pip install -q --disable-pip-version-check "$PIPELINE_WHL" "$DEMO_WHL[text]"

# -- models ----------------------------------------------------------------------------------------
if [ -n "$MODELS" ]; then
    # Refuse a folder whose files no longer match its manifest.json, or whose fusion.json was tuned on
    # other checkpoints; the app's "Import models" applies the same checks (see demo/README.md).
    "$PY" -m vocalocate_demo.cli release "$MODELS" >/dev/null \
        || die "the models in $MODELS failed verification; see the message above"
    DEST="$HOME_DIR/lake/models/installed"
    mkdir -p "$DEST"
    found=0
    for pt in "$MODELS"/*.pt; do
        if [ -f "$pt" ]; then cp -f "$pt" "$DEST/"; found=1; fi
    done
    [ "$found" = 1 ] || die "no .pt files in $MODELS"
    for f in fusion.json manifest.json; do
        if [ -f "$MODELS/$f" ]; then cp -f "$MODELS/$f" "$DEST/"; else rm -f "$DEST/$f"; fi
    done
fi

# -- VocaLocate.app in ~/Applications --------------------------------------------------------------
xml_escape() { printf '%s' "$1" | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g'; }
sh_quote() { printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"; }

APP="$APPS_DIR/VocaLocate.app"
mkdir -p "$APP/Contents/MacOS"
cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key><string>VocaLocate</string>
    <key>CFBundleDisplayName</key><string>VocaLocate</string>
    <key>CFBundleIdentifier</key><string>org.vocalocate.app</string>
    <key>CFBundleExecutable</key><string>VocaLocate</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>0.1.0</string>
    <key>LSMinimumSystemVersion</key><string>11.0</string>
</dict>
</plist>
EOF
cat > "$APP/Contents/MacOS/VocaLocate" <<EOF
#!/bin/bash
# Opens VocaLocate (written by install_macos.sh; re-run the installer to update it).
export VOCALOCATE_HOME=$(sh_quote "$HOME_DIR")
exec $(sh_quote "$VENV/bin/vocalocate") "\$@"
EOF
chmod +x "$APP/Contents/MacOS/VocaLocate"

# -- start the server at login (LaunchAgent) -------------------------------------------------------
if [ "$AUTOSTART" = 1 ]; then
    mkdir -p "$AGENTS_DIR" "$HOME_DIR/logs"
    PLIST="$AGENTS_DIR/$LABEL.plist"
    cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key><string>$LABEL</string>
    <key>ProgramArguments</key>
    <array>
        <string>$(xml_escape "$PY")</string>
        <string>-m</string>
        <string>vocalocate_demo.desktop</string>
        <string>--serve</string>
    </array>
    <key>EnvironmentVariables</key>
    <dict><key>VOCALOCATE_HOME</key><string>$(xml_escape "$HOME_DIR")</string></dict>
    <key>RunAtLoad</key><true/>
    <key>StandardOutPath</key><string>$(xml_escape "$HOME_DIR/logs/server.log")</string>
    <key>StandardErrorPath</key><string>$(xml_escape "$HOME_DIR/logs/server.log")</string>
</dict>
</plist>
EOF
    echo "autostart: $PLIST (starts the server at your next login; delete the file to turn it off)"
fi

echo "VocaLocate installed in $VENV"
echo "Open it from $APP (Launchpad or Spotlight: \"VocaLocate\"), or run: $(sh_quote "$VENV/bin/vocalocate")"

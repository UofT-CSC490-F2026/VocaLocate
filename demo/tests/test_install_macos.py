"""scripts/install_macos.sh: valid bash, and the cheap paths that need no network or macOS.

The full install (venv, wheels, VocaLocate.app, LaunchAgent) was run by hand against a throwaway HOME
with VOCALOCATE_INSTALL_ANY_OS=1; these tests only guard against syntax errors and the early exits.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "install_macos.sh"
BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(BASH is None or sys.platform == "win32",
                                reason="needs a POSIX bash (Windows may resolve bash to WSL)")


def run(*args, env=None):
    return subprocess.run([BASH, str(SCRIPT), *args], capture_output=True, text=True, timeout=60,
                          env=env)


def test_syntax():
    assert subprocess.run([BASH, "-n", str(SCRIPT)], capture_output=True).returncode == 0


def test_help_lists_the_options():
    out = run("--help")
    assert out.returncode == 0
    for opt in ("--wheels", "--models", "--python", "--autostart"):
        assert opt in out.stdout


def test_unknown_option_fails():
    out = run("--nope")
    assert out.returncode == 2 and "unknown option: --nope" in out.stderr


@pytest.mark.skipif(sys.platform == "darwin", reason="the guard only fires off macOS")
def test_refuses_to_run_off_macos(tmp_path):
    out = run(env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)})
    assert out.returncode == 1 and "this installer is for macOS" in out.stderr
    assert not any(tmp_path.iterdir())  # wrote nothing


def test_rejects_a_python_older_than_3_11(tmp_path):
    old = tmp_path / "python3"
    old.write_text("#!/bin/sh\nexit 1\n")  # what `python3 -c 'version check'` does on 3.9
    old.chmod(0o755)
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "VOCALOCATE_INSTALL_ANY_OS": "1"}
    out = run("--python", str(old), env=env)
    assert out.returncode == 1 and "is not Python 3.11 or newer" in out.stderr

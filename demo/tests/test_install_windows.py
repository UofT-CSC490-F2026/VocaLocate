"""scripts/install_windows.ps1: valid PowerShell, and the early checks that run before anything is written.

The full install (venv, wheels, Start-menu shortcut) is run by hand; these tests only guard against
syntax errors and the up-front checks on -Wheels and the Python version. Every case points
LOCALAPPDATA at a throwaway folder and asserts nothing was created there.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "install_windows.ps1"
POWERSHELL = shutil.which("pwsh") or shutil.which("powershell")
pytestmark = pytest.mark.skipif(POWERSHELL is None, reason="needs pwsh or Windows PowerShell")


def run(tmp_path, *args):
    local = tmp_path / "localappdata"
    local.mkdir(exist_ok=True)
    env = {**os.environ, "LOCALAPPDATA": str(local)}
    out = subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                          "-File", str(SCRIPT), *args],
                         capture_output=True, text=True, timeout=120, env=env)
    assert not any(local.iterdir())  # failed before writing anything
    return out


def wheels(tmp_path):
    d = tmp_path / "wheels"
    d.mkdir()
    (d / "vocalocate_pipeline-0.1.0-py3-none-any.whl").write_bytes(b"")
    (d / "vocalocate_demo-0.1.0-py3-none-any.whl").write_bytes(b"")
    return d


def fake_python(tmp_path, version):
    """An executable that answers the installer's version probe like a Python `version` would."""
    if sys.platform == "win32":
        exe = tmp_path / "python.cmd"
        exe.write_text(f"@echo off\r\necho {version}\r\necho {exe}\r\n")
    else:
        exe = tmp_path / "python"
        exe.write_text(f"#!/bin/sh\necho {version}\necho {exe}\n")
        exe.chmod(0o755)
    return exe


def test_parses():
    check = ("$e = $null; [System.Management.Automation.Language.Parser]::ParseFile("
             f"'{SCRIPT}', [ref]$null, [ref]$e) | Out-Null; $e.Count")
    out = subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-Command", check],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and out.stdout.strip() == "0", out.stdout + out.stderr


def test_missing_wheels_folder(tmp_path):
    out = run(tmp_path, "-Wheels", str(tmp_path / "nope"))
    assert out.returncode == 1
    assert "-Wheels folder" in out.stderr and "does not exist" in out.stderr
    assert "pip wheel --no-deps ./pipeline ./demo -w wheels" in out.stderr


def test_empty_wheels_folder(tmp_path):
    (tmp_path / "wheels").mkdir()
    out = run(tmp_path, "-Wheels", str(tmp_path / "wheels"))
    assert out.returncode == 1
    assert "vocalocate_pipeline-*.whl or vocalocate_demo-*.whl" in out.stderr
    assert "pip wheel" in out.stderr


def test_one_wheel_missing(tmp_path):
    d = wheels(tmp_path)
    (d / "vocalocate_demo-0.1.0-py3-none-any.whl").unlink()
    out = run(tmp_path, "-Wheels", str(d))
    assert out.returncode == 1
    assert "no vocalocate_demo-*.whl in" in out.stderr and "vocalocate_pipeline" not in out.stderr


def test_rejects_a_python_older_than_3_11(tmp_path):
    old = fake_python(tmp_path, "3.10")
    out = run(tmp_path, "-Wheels", str(wheels(tmp_path)), "-Python", str(old))
    assert out.returncode == 1
    assert "needs Python 3.11 or newer" in out.stderr and "is Python 3.10" in out.stderr
    assert "-Python" in out.stderr and "py -3.12" in out.stderr


def test_rejects_a_python_that_does_not_run(tmp_path):
    out = run(tmp_path, "-Wheels", str(wheels(tmp_path)), "-Python", str(tmp_path / "missing.exe"))
    assert out.returncode == 1
    assert "needs Python 3.11 or newer" in out.stderr and "did not run" in out.stderr

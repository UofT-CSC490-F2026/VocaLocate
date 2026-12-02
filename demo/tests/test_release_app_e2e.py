"""The installed app end to end: `vocalocate --serve --home <dir>`, then a model release folder imported,
a sound folder indexed and searched by voice, the way a user does it after installing.

The pieces have their own tests (test_release.py for manifests and imports, test_desktop.py for the routes,
test_launcher.py for serve_main); this one runs them as one flow through the real backend entry point
(`desktop.main`, in a thread) and its files in the data dir: server.json, settings.json, logs/server.log.
CLAP is the deterministic fake (never downloaded) and the checkpoints are tiny untrained ones.
"""

import base64
import json
import logging
import os
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from vocalocate_demo import app as app_mod
from vocalocate_demo import desktop, release
from vocalocate_demo import train as T
from vocalocate_demo.model import DualEncoder
from vocalocate_demo.names import APP_MODELS
from vocalocate_demo.text import ClapScorer


@pytest.fixture
def restore_logging():
    """serve_main reconfigures the root logger (basicConfig(force=True)); put pytest's handlers back."""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    for h in list(root.handlers):
        if h not in handlers:
            root.removeHandler(h)
            h.close()
    for h in handlers:
        if h not in root.handlers:
            root.addHandler(h)
    root.setLevel(level)


def _ckpt(path: Path, version: str, seed: int = 0) -> None:
    """A tiny untrained checkpoint in the format train.save writes. Like the recipe's shared model, one
    tower embeds both imitations and sounds, so a library sound used as the query finds itself first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    tcfg = T.TrainConfig(frames=64, device="cpu", seed=seed)
    T.save(DualEncoder(dim=16, width=4, frames=64, shared=True), path, tcfg, {"model_version": version})


def _release(root: Path, version: str = "e2e-shared", seed: int = 0) -> Path:
    """A release folder as training leaves it: shared.pt, a fusion.json bound to it, then manifest.json."""
    _ckpt(root / "shared.pt", version, seed)
    release.write_fusion(root, "clap:fake", {"shared": 0.7})
    assert release.refresh_manifest(root, APP_MODELS, source="e2e") is not None
    return root


def _sounds(root: Path) -> Path:
    """Six short sounds of different kinds (tones, noise, clicks, a sweep), in two subfolders."""
    rng = np.random.default_rng(0)
    sr = 32_000
    t = np.arange(sr // 2) / sr
    clicks = np.zeros_like(t)
    clicks[:: sr // 20] = 1.0
    waves = [
        np.sin(2 * np.pi * 220 * t) * np.exp(-3 * t),  # low beep
        rng.standard_normal(t.size) * np.exp(-12 * t),  # noise burst
        np.sin(2 * np.pi * 3_000 * t),  # high tone
        np.convolve(clicks, np.exp(-np.arange(64) / 8), "same"),  # click train
        np.sin(2 * np.pi * (200 + 6_000 * t) * t),  # rising sweep
        np.cumsum(rng.standard_normal(t.size)) / 100,  # rumble
    ]
    for i, wave in enumerate(waves):
        sub = root / ("impacts" if i % 2 else "beeps")
        sub.mkdir(parents=True, exist_ok=True)
        sf.write(sub / f"clip_{i:02d}.wav", (0.3 * wave / np.abs(wave).max()).astype(np.float32), sr)
    return root


def _call(base, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _wait(cond, timeout=120.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def backend(monkeypatch, tmp_path, restore_logging):
    """`vocalocate --serve --home <tmp>/home` in a thread; yields (home, base url, AppState); always stopped."""
    home = tmp_path / "home"
    # A copy of the environment: --home sets VOCALOCATE_HOME and serve_main hides the GPUs
    # (CUDA_VISIBLE_DEVICES=""); neither may leak into later tests.
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "VOCALOCATE_DEVICE", "VOCALOCATE_HOME")}
    monkeypatch.setattr(os, "environ", env)
    servers, states = [], []

    def serve_free(state, host, port):  # any free port, not 8765: a real VocaLocate may be running
        servers.append(app_mod.serve(state, host, 0))
        return servers[-1]

    real_build = desktop.build_state

    def build(h):
        state = real_build(h, text=False)  # never load (or download) the real CLAP
        state.clap, state.text_state = ClapScorer(backend="fake"), "ready"
        states.append(state)
        return state

    monkeypatch.setattr(app_mod, "serve_free", serve_free)
    monkeypatch.setattr(desktop, "build_state", build)
    monkeypatch.setattr(desktop, "start_backend", lambda h: pytest.fail("the backend asked to restart"))
    result = {}
    thread = threading.Thread(target=lambda: result.update(code=desktop.main(["--serve", "--home", str(home)])),
                              name="e2e-backend", daemon=True)
    thread.start()
    try:
        assert _wait(lambda: desktop.read_server_info(home) is not None), "the backend wrote no server.json"
        port = desktop.read_server_info(home)["port"]
        assert port == servers[0].server_address[1] and desktop.running_port(home) == port
        yield home, f"http://127.0.0.1:{port}", states[0]
    finally:
        for server in servers:
            server.shutdown()
        thread.join(30)
    assert not thread.is_alive() and result["code"] == 0
    assert desktop.read_server_info(home) is None  # removed on a clean stop


def test_import_a_release_folder_index_and_search_by_voice(tmp_path, backend):
    home, base, state = backend
    assert os.environ["VOCALOCATE_HOME"] == str(home)
    st = _call(base, "/api/status")[1]
    assert st["needs"] == ["models", "library"] and st["home"] == str(home)

    # A release folder written the way training writes one is installed as the active release.
    good = _release(tmp_path / "release-v1")
    manifest = release.read_manifest(good)
    status, res = _call(base, "/api/models/import", {"path": str(good)})
    assert status == 200, res
    assert [m["name"] for m in res["models"]] == ["shared"]
    assert res["release"]["release"] == manifest["release"]
    assert res["release"]["fusion"] == {"clap": "clap:fake", "alpha": {"shared": 0.7}, "bound": True}
    installed = home / "lake" / "models" / "installed"
    assert release.sha256(installed / "shared.pt") == manifest["models"]["shared"]["sha256"]
    assert _call(base, "/api/status")[1]["alphas"] == {"shared": 0.7}  # same CLAP as α was tuned with

    # A library is indexed in the background until GET /api/libraries/<name> says ready.
    sounds = _sounds(tmp_path / "My Sounds")
    status, lib = _call(base, "/api/libraries", {"name": "My Sounds", "roots": [str(sounds)]})
    assert status == 202 and lib["saved"] is True
    assert desktop.load_settings(home)["libraries"] == [{"name": "My Sounds", "roots": [str(sounds.resolve())]}]
    path = "/api/libraries/" + urllib.parse.quote("My Sounds")
    assert _wait(lambda: _call(base, path)[1]["state"] in ("ready", "error"))
    lib = _call(base, path)[1]
    assert lib["state"] == "ready", lib["message"]
    assert lib["files"] == 6 and lib["models_ready"] == ["shared"]

    # Searching with one of the library's own sounds finds that file first, by voice alone and with a hint.
    target = sounds / "impacts" / "clip_03.wav"
    wav = base64.b64encode(target.read_bytes()).decode()
    status, res = _call(base, "/api/search", {"library": "My Sounds", "audio": wav, "k": 3})
    assert status == 200, res
    assert res["model"] == "shared" and len(res["results"]) == 3
    print("SCORES", [(Path(h["path"]).name, h["score"]) for h in res["results"]])
    assert Path(res["results"][0]["path"]).resolve() == target.resolve()
    assert _wait(lambda: all(i.clap is not None for i in state.libraries["My Sounds"].indexes.values()))
    status, res = _call(base, "/api/search", {"library": "My Sounds", "audio": wav, "text": "a short beep", "k": 3})
    assert status == 200 and "text_ignored" not in res and "text_score" in res["results"][0]
    assert "query embedding" in res["reused"]
    status, res = _call(base, "/api/text-search", {"library": "My Sounds", "text": "impacts", "k": 3})
    assert status == 200 and res["results"]

    # A fusion.json tuned on a different shared.pt is refused, and the installed release stays.
    stale = tmp_path / "release-stale"
    _ckpt(stale / "shared.pt", "e2e-shared", seed=0)
    release.write_fusion(stale, "clap:fake", {"shared": 0.7})
    _ckpt(stale / "shared.pt", "e2e-shared-retrained", seed=1)  # retrained after the text test
    status, err = _call(base, "/api/models/import", {"path": str(stale)})
    assert status == 400 and "was tuned on a different shared.pt" in err["error"]

    # So is a release whose files changed after its manifest.json was written.
    for name, tamper in (("checkpoint", lambda d: _ckpt(d / "shared.pt", "e2e-shared", seed=2)),
                         ("fusion", lambda d: release.write_fusion(d, "clap:fake", {"shared": 0.2}))):
        bad = shutil.copytree(good, tmp_path / f"release-tampered-{name}")
        tamper(bad)
        status, err = _call(base, "/api/models/import", {"path": str(bad)})
        assert status == 400 and "does not match manifest.json" in err["error"], (name, err)

    info = _call(base, "/api/models/releases")[1]
    assert info["active"]["release"] == manifest["release"] and info["active"]["modified"] is False
    assert [r["release"] for r in info["releases"]] == [manifest["release"]]  # nothing refused was kept
    assert _call(base, path)[1]["state"] == "ready"
    status, res = _call(base, "/api/search", {"library": "My Sounds", "audio": wav, "k": 1})
    assert status == 200 and Path(res["results"][0]["path"]).resolve() == target.resolve()

    log = (home / "logs" / "server.log").read_text(encoding="utf-8")
    assert f"serving {home}" in log
    assert "library_My Sounds: 6 unique files" in log and "library flow:" in log and "'n_ok': 6" in log

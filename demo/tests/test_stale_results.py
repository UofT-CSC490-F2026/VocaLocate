"""Old results after a rescan (#88): a result's id is its position in the library index, and a rescan can
reorder that index. Preview and "Show in folder" must open the clip the result showed, or refuse with 409
("out of date"); never a different clip, and never a file the library index does not hold.
"""

import base64
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from vocalocate_pipeline.config import PipelineConfig
from vocalocate_demo import desktop, search
from vocalocate_demo import train as T
from vocalocate_demo.app import AppState, Library, StaleResult, serve
from vocalocate_demo.model import DualEncoder

STALE = "This result is out of date. Search again."


def _state(home: Path) -> AppState:
    cfg = PipelineConfig(lake_root=home / "lake", workers=1)
    return AppState(cfg, desktop.SOURCE, home=home, autostart_dir=home / "fake_startup", text_auto=False)


def _wav(path: Path, hz: float) -> Path:
    t = np.arange(16_000) / 32_000
    sf.write(path, (0.3 * np.sin(2 * np.pi * hz * t)).astype(np.float32), 32_000)
    return path


def _call(base, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if r.headers.get_content_type() == "application/json" else raw)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _wait_ready(base, name):
    for _ in range(1800):
        lib = _call(base, "/api/libraries/" + urllib.parse.quote(name))[1]
        if lib["state"] in ("ready", "error"):
            break
        time.sleep(0.1)
    assert lib["state"] == "ready", lib["message"]
    return lib


def _audio(base, lib, hit):
    return _call(base, f"/api/audio/{urllib.parse.quote(lib)}/{hit['id']}?path={urllib.parse.quote(hit['path'])}")


def test_an_old_result_opens_its_own_clip_after_a_rescan(tmp_path):
    out = tmp_path / "trained"
    T.save(DualEncoder(dim=16, width=4, frames=64), out / "metadata.pt", T.TrainConfig(frames=64, device="cpu"),
           {"model_version": "test-metadata"})
    root = tmp_path / "sounds"
    root.mkdir()
    a, b = _wav(root / "a.wav", 220), _wav(root / "b.wav", 440)
    outside = _wav(tmp_path / "outside.wav", 330)

    state = _state(tmp_path / "home")
    revealed = []
    state.reveal_file = revealed.append
    state.import_models(str(out))
    server = serve(state, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        _call(base, "/api/libraries", {"name": "sfx", "roots": [str(root)]})
        _wait_ready(base, "sfx")
        query = base64.b64encode(b.read_bytes()).decode()
        res = _call(base, "/api/search", {"library": "sfx", "audio": query, "k": 2})[1]
        old_b = next(h for h in res["results"] if Path(h["path"]).name == "b.wav")
        old_a = next(h for h in res["results"] if Path(h["path"]).name == "a.wav")
        assert old_b["id"] == 1  # [a.wav, b.wav]

        a.unlink()
        c = _wav(root / "c.wav", 660)
        assert _call(base, "/api/libraries/sfx/rescan", {})[0] == 202
        _wait_ready(base, "sfx")
        # The index is now [b.wav, c.wav]: id 1 alone names c.wav (the bug), the result's path keeps b.wav.
        assert state.library_file("sfx", 1) == Path(old_b["path"]).with_name("c.wav")
        assert _audio(base, "sfx", old_b) == (200, b.read_bytes())
        status, _ = _call(base, "/api/reveal", {"library": "sfx", "id": old_b["id"], "path": old_b["path"]})
        assert status == 200 and revealed == [Path(old_b["path"])]

        # The removed file is stale: 409, never b.wav (which now holds a.wav's old id 0).
        assert _audio(base, "sfx", old_a) == (409, {"error": STALE})
        assert _call(base, "/api/reveal", {"library": "sfx", "id": old_a["id"], "path": old_a["path"]}) == \
            (409, {"error": STALE})
        # A path outside the library index is never served or revealed, whatever the id.
        forged = {"id": 0, "path": str(outside)}
        assert _audio(base, "sfx", forged) == (409, {"error": STALE})
        assert _call(base, "/api/reveal", {"library": "sfx", **forged})[0] == 409
        assert revealed == [Path(old_b["path"])]
        assert c.exists()
    finally:
        server.shutdown()
        server.server_close()


def test_library_file_checks_the_result_path(tmp_path):
    state = _state(tmp_path)
    lib = Library(name="sfx", roots=[str(tmp_path)])
    # A progressive partial: a path-ordered prefix of the library, so its ids stay valid in later indexes.
    lib.indexes["m"] = search.LibraryIndex(clip_ids=["b", "c"], paths=["/l/b.wav", "/l/c.wav"], projects=[None] * 2,
                                           vectors=np.zeros((2, 2), np.float32), n_embedded=0, total=3)
    state.libraries["sfx"] = lib
    assert state.library_file("sfx", 1) == Path("/l/c.wav")  # no path: the id alone, as before
    assert state.library_file("sfx", 1, "/l/c.wav") == Path("/l/c.wav")
    assert state.library_file("sfx", 0, "/l/c.wav") == Path("/l/c.wav")  # moved: found by its path
    assert state.library_file("sfx", 7, "/l/b.wav") == Path("/l/b.wav")  # an id past the end, too
    assert state.library_file("sfx", -1, "/l/b.wav") == Path("/l/b.wav")
    with pytest.raises(StaleResult, match="out of date"):
        state.library_file("sfx", 0, "/l/a.wav")
    with pytest.raises(KeyError):
        state.library_file("sfx", 2)
    with pytest.raises(KeyError):
        state.library_file("nope", 0, "/l/b.wav")

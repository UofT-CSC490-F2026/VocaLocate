"""Progressive indexing: on a library's first index, clips already embedded are searchable while the rest embeds."""

import types
from pathlib import Path

import numpy as np
import pytest

from vocalocate_pipeline.config import PipelineConfig
from vocalocate_pipeline.lake import Lake
from vocalocate_pipeline.schemas import to_table
from vocalocate_demo import app, search
from vocalocate_demo.app import AppState, Library
from vocalocate_demo.search import ClapAudio, LibraryIndex


# -- search.index_library ------------------------------------------------------------------------------------
def _vec(cid: str) -> list[float]:
    return [float(int(cid[1:])), 1.0]


def _run(tmp_path, monkeypatch, rows, cached=()):
    """index_library over `rows` (no scan) with a fake encoder; 2-clip chunks. Returns (final, published, embedded)."""
    cfg = PipelineConfig(lake_root=tmp_path / "lake", workers=1)
    if cached:
        Lake(cfg.lake_root).write("embeddings", "library_lib__v1", to_table("embeddings", [
            {"clip_id": c, "source": "library_lib", "model_version": "v1", "tower": "sfx", "vector": _vec(c)}
            for c in cached]))
    embedded = []

    def embed(model, feats, chunk, tower, tcfg):
        embedded.append(list(chunk))
        return [np.array(_vec(c), dtype=np.float32) for c in chunk]

    monkeypatch.setattr(search, "_library_rows", lambda cfg, library: rows)
    monkeypatch.setattr(search, "embed", embed)
    monkeypatch.setattr(search, "EMBED_CHUNK", 2)
    published = []
    final = search.index_library(cfg, [], "lib", None, None, "v1", scan=False, publish=published.append)
    return final, published, embedded


def _rows(n):
    rows = [(f"c{i}", f"/lib/{i:02d}.wav", f"p{i}", f"/feat/{i}.npy") for i in range(n)]
    rows.insert(2, ("c1", "/lib/01b.wav", "dup", "/feat/1.npy"))  # same clip under a second path
    return rows


def test_first_index_publishes_growing_prefixes_of_the_final_order(tmp_path, monkeypatch):
    final, published, embedded = _run(tmp_path, monkeypatch, _rows(5))
    assert embedded == [["c0", "c1"], ["c2", "c3"], ["c4"]]
    assert [p.clip_ids for p in published] == [["c0", "c1"], ["c0", "c1", "c2", "c3"]]  # none after the last chunk
    assert final.total is None and final.clip_ids == [f"c{i}" for i in range(5)] and final.n_embedded == 5
    assert final.paths[1] == "/lib/01.wav" and final.projects[1] == "p1"  # the first path of a duplicate clip
    for p in published:
        n = len(p.clip_ids)
        assert p.total == 5 and p.n_embedded == 0
        assert p.paths == final.paths[:n] and p.projects == final.projects[:n]
        assert np.array_equal(p.vectors, final.vectors[:n]) and p.vectors.dtype == np.float32
    assert published[0].vectors is not published[1].vectors  # an earlier partial is never mutated


def test_a_scattered_cache_publishes_only_the_covered_prefix(tmp_path, monkeypatch):
    # c2 is cached: the first chunk (c0, c1) reaches it, so the prefix jumps to c0..c2.
    final, published, embedded = _run(tmp_path, monkeypatch, _rows(6), cached=["c2", "c5"])
    assert embedded == [["c0", "c1"], ["c3", "c4"]]
    assert [p.clip_ids for p in published] == [["c0", "c1", "c2"]]
    assert np.array_equal(published[0].vectors, final.vectors[:3]) and final.n_embedded == 4


def test_nothing_published_without_a_callback_or_new_clips(tmp_path, monkeypatch):
    final, published, embedded = _run(tmp_path, monkeypatch, _rows(3), cached=["c0", "c1", "c2"])
    assert embedded == [] and published == [] and final.n_embedded == 0
    final, published, _ = _run(tmp_path / "x", monkeypatch, _rows(2))
    assert published == [] and final.clip_ids == ["c0", "c1"]  # one chunk: only the final index


# -- AppState._index ------------------------------------------------------------------------------------------
def _index(ids, total=None):
    return LibraryIndex(clip_ids=list(ids), paths=[f"/lib/{c}.wav" for c in ids], projects=[None] * len(ids),
                        vectors=np.eye(4, dtype=np.float32)[: len(ids)], n_embedded=0, total=total)


def _state(tmp_path, models=("shared",), clap=None):
    state = AppState(PipelineConfig(lake_root=tmp_path / "lake", workers=1), "sfx_meta", clap=clap)
    for m in models:
        state.models[m] = (None, None, f"v-{m}")
    state.available_models = lambda: list(models)
    lib = Library("lib", [str(tmp_path)])
    state.libraries["lib"] = lib
    return state, lib


def test_search_during_a_first_index_covers_only_the_embedded_clips(tmp_path, monkeypatch):
    built = []

    def build(cfg, library, idx, clap, lock=None):
        built.append(list(idx.clip_ids))
        idx.clap = ClapAudio(np.ones((len(idx.clip_ids), 2), np.float32), np.arange(len(idx.clip_ids)), "v")
        return idx.clap

    monkeypatch.setattr(app, "_clap_matrix", build)
    monkeypatch.setattr(app, "embed_query", lambda *a, **k: np.array([0, 0, 0, 1], np.float32))  # matches clip 3
    state, lib = _state(tmp_path, clap=types.SimpleNamespace(version="v"))
    seen = {}

    def index_library(*args, progress, publish, **kwargs):
        assert lib.state == "scanning"
        progress(2, 4)
        assert lib.state == "embedding" and lib.message == f"Embedding with {app.MODEL_LABELS['shared']}"
        publish(_index("ab", total=4))
        status = lib.public()
        assert status["searchable"] == {"clips": 2, "total": 4} and status["files"] is None
        assert status["models_ready"] == ["shared"] and status["state"] == "embedding"
        res = state.search("lib", None, b"take", "", k=10)
        seen["partial"] = [(h["id"], h["path"]) for h in res["results"]]
        assert res["searched"] == 2 and {h["path"] for h in res["results"]} == {"/lib/a.wav", "/lib/b.wav"}
        hinted = state.search("lib", None, b"take", "metal", k=10)
        assert "finishes indexing" in hinted["text_ignored"] and hinted["alpha"] is None
        typed = state.text_search("lib", "a", k=5)
        assert "still indexing" in typed["note"] and typed["searched"] == 2
        state.warm_text(lib)  # CLAP finished loading mid-index: no matrix for a prefix that is about to grow
        assert built == [] and lib.indexes["shared"].clap is None
        progress(3, 4)  # the second chunk: state stays embedding
        publish(_index("abc", total=4))
        return _index("abcd")

    monkeypatch.setattr(app, "index_library", index_library)
    state._index(lib)
    assert lib.state == "ready" and lib.indexes["shared"].total is None
    status = lib.public()
    assert status["searchable"] is None and status["files"] == 4
    assert built == [list("abcd")]  # the final index alone is warmed
    # Ids from the partial search still name the same files in the final index.
    assert seen["partial"] and all(state.library_file("lib", i) == Path(p) for i, p in seen["partial"])
    res = state.search("lib", None, b"take", "", k=10)
    assert res["searched"] == 4 and res["results"][0]["path"] == "/lib/d.wav"


def test_only_the_first_model_of_a_first_index_publishes(tmp_path, monkeypatch):
    state, lib = _state(tmp_path, models=("shared", "metadata"))
    calls = []

    def index_library(*args, progress, **kwargs):
        calls.append(sorted(kwargs))
        progress(1, 1)
        if "publish" in kwargs:
            kwargs["publish"](_index("a", total=2))
        return _index("ab")

    monkeypatch.setattr(app, "index_library", index_library)
    state._index(lib)
    # The second model would otherwise shadow the complete first one with a partial.
    assert calls == [["lock", "publish", "scan"], ["lock", "scan"]]
    assert lib.state == "ready" and all(i.total is None for i in lib.indexes.values())
    calls.clear()
    state._index(lib)  # a re-index: the previous indexes stay searchable, nothing partial is published
    assert calls == [["lock", "scan"], ["lock", "scan"]] and lib.state == "ready"


@pytest.mark.parametrize("change", ["deleted", "replaced"])
def test_no_partial_for_a_library_deleted_or_replaced_mid_index(tmp_path, monkeypatch, change):
    state, lib = _state(tmp_path)

    def index_library(*args, publish, **kwargs):
        if change == "deleted":
            del state.libraries["lib"]
        else:
            state.libraries["lib"] = Library("lib", lib.roots)
        publish(_index("a", total=2))
        return _index("ab")

    monkeypatch.setattr(app, "index_library", index_library)
    assert state._index_locked(lib) is False
    assert lib.indexes == {}
    if change == "replaced":
        assert state.libraries["lib"].indexes == {}


def test_a_replacement_library_does_not_inherit_a_partial(tmp_path, monkeypatch):
    state, lib = _state(tmp_path)
    monkeypatch.setattr(state, "_queue_index", lambda lib: None)
    lib.roots = [str(tmp_path.resolve())]
    lib.indexes = {"shared": _index("a", total=2)}
    assert state.add_library("lib", [str(tmp_path)]).indexes == {}
    lib = state.libraries["lib"]
    lib.indexes = {"shared": _index("ab")}
    assert state.add_library("lib", [str(tmp_path)]).indexes == {"shared": lib.indexes["shared"]}


def test_a_failed_first_index_drops_its_partial(tmp_path, monkeypatch):
    state, lib = _state(tmp_path)

    def index_library(*args, publish, **kwargs):
        publish(_index("a", total=2))
        raise OSError("disk gone")

    monkeypatch.setattr(app, "index_library", index_library)
    state._index(lib)
    assert lib.state == "error" and "disk gone" in lib.message
    assert lib.indexes == {} and lib.public()["searchable"] is None
    # A failed re-index keeps its complete indexes, in the same dict (a running warm_text checks identity).
    lib.indexes["shared"] = done = _index("ab")
    before = lib.indexes
    monkeypatch.setattr(app, "index_library", lambda *a, **k: (_ for _ in ()).throw(OSError("again")))
    state._index(lib)
    assert lib.state == "error" and lib.indexes is before and lib.indexes == {"shared": done}


# -- the real pipeline ---------------------------------------------------------------------------------------
def test_real_first_index_publishes_prefixes_of_the_final_index(tmp_path, monkeypatch):
    from test_app_state import _checkpoints, _sounds, _state as _desktop_state, _wait

    monkeypatch.setattr(search, "EMBED_CHUNK", 2)
    real, partials = app.index_library, []

    def recording(*args, **kwargs):
        if "publish" in kwargs:
            publish = kwargs["publish"]

            def spy(partial):
                partials.append((args[5], partial))
                publish(partial)

            kwargs["publish"] = spy
        return real(*args, **kwargs)

    monkeypatch.setattr(app, "index_library", recording)
    state = _desktop_state(tmp_path / "home")
    state.import_models(str(_checkpoints(tmp_path / "v1", {"metadata": "m1", "retrieval": "r1"})))
    lib = state.add_library("sfx", [str(_sounds(tmp_path / "sfx"))])
    assert _wait(lambda: lib.state in ("ready", "error"))
    assert lib.state == "ready", lib.message
    assert len({v for v, _ in partials}) == 1  # the first model only
    assert [len(p.clip_ids) for _, p in partials] == [2, 4]
    status = lib.public()
    assert status["files"] == 6 and status["searchable"] is None and status["models_ready"] == ["metadata", "retrieval"]
    for name, idx in lib.indexes.items():
        for _, p in partials:
            n = len(p.clip_ids)
            assert p.clip_ids == idx.clip_ids[:n] and p.paths == idx.paths[:n]
        if state.model(name)[2] == partials[0][0]:
            assert all(np.allclose(p.vectors, idx.vectors[: len(p.clip_ids)], atol=1e-5) for _, p in partials)
    wav = next((tmp_path / "sfx").glob("*.wav")).read_bytes()
    res = state.search("sfx", None, wav, "", k=3)
    assert res["searched"] == 6 and len(res["results"]) == 3

"""AppState's latency work: index-time CLAP precompute (warm_text), hints during a precompute, timings, query path set-up."""

import types

import numpy as np

from vocalocate_pipeline.config import PipelineConfig
from vocalocate_demo import app, search
from vocalocate_demo import text as text_mod
from vocalocate_demo.app import AppState, Library
from vocalocate_demo.model import DualEncoder
from vocalocate_demo.search import ClapAudio, LibraryIndex
from vocalocate_demo.train import TrainConfig


def _index(ids):
    return LibraryIndex(clip_ids=list(ids), paths=[f"/lib/{c}.wav" for c in ids], projects=[None] * len(ids),
                        vectors=np.eye(len(ids), dtype=np.float32), n_embedded=0)


def _state(tmp_path, clap=None):
    return AppState(PipelineConfig(lake_root=tmp_path / "lake", workers=1), "sfx_meta", clap=clap)


def _count_builds(monkeypatch):
    built = []

    def build(cfg, library, idx, clap, lock=None):  # like search.clap_matrix: a built index is left alone
        if idx.clap is not None:
            return idx.clap
        built.append(library)
        idx.clap = ClapAudio(np.ones((len(idx.clip_ids), 2), np.float32), np.arange(len(idx.clip_ids)), "v")
        return idx.clap

    monkeypatch.setattr(app, "_clap_matrix", build)
    return built


def test_warm_text_builds_once_per_clip_list(tmp_path, monkeypatch):
    built = _count_builds(monkeypatch)
    lib = Library("lib", [])
    _state(tmp_path).warm_text(lib)  # no CLAP: nothing to do
    warmed = []
    state = _state(tmp_path, clap=types.SimpleNamespace(warm_up=lambda: warmed.append(1)))
    state.warm_text(lib)  # no index yet
    assert built == [] and warmed == []
    lib.indexes = {"a": _index("xyz"), "b": _index("xyz"), "c": _index("zyx")}
    state.warm_text(lib)
    assert built == ["lib", "lib"] and warmed == [1]  # b shares a's matrix; c lists the clips in another order
    assert lib.indexes["b"].clap is lib.indexes["a"].clap and lib.indexes["c"].clap is not None


def test_warm_text_failure_is_logged_not_raised(tmp_path, monkeypatch, caplog):
    def boom(*a, **k):
        raise OSError("disk gone")

    monkeypatch.setattr(app, "_clap_matrix", boom)
    lib = Library("lib", [], indexes={"a": _index("xy")})
    _state(tmp_path, clap=object()).warm_text(lib)
    assert "preparing text hints for lib failed" in caplog.text


def test_reindex_keeps_the_matrix_of_unchanged_clips_and_warms_new_ones(tmp_path, monkeypatch):
    built = _count_builds(monkeypatch)
    state = _state(tmp_path, clap=object())
    state.models["shared"] = (None, None, "v1")
    monkeypatch.setattr(state, "available_models", lambda: ["shared"])
    scans = iter([list("abc"), list("abc"), list("abcd")])
    monkeypatch.setattr(app, "index_library", lambda *a, **k: _index(next(scans)))
    lib = Library("lib", [str(tmp_path)])
    state.libraries["lib"] = lib
    state._index(lib)
    first = lib.indexes["shared"].clap
    assert built == ["lib"] and first is not None
    state._index(lib)  # same clips: the fresh index takes the old matrix, nothing is rebuilt
    assert built == ["lib"] and lib.indexes["shared"].clap is first
    state._index(lib)  # a new clip: rebuilt (only the new clip is CLAP-embedded, via the lake cache)
    assert built == ["lib", "lib"]


def test_clap_load_warms_existing_libraries(tmp_path, monkeypatch):
    built = _count_builds(monkeypatch)
    monkeypatch.setattr(text_mod, "ClapScorer", lambda device: types.SimpleNamespace(version="v"))
    state = _state(tmp_path)
    state.libraries["lib"] = Library("lib", [], indexes={"m": _index("ab")})
    state._load_clap()
    assert state.text_state == "ready" and built == ["lib"]


def test_hint_during_a_precompute_answers_voice_only(tmp_path, monkeypatch):
    state = _state(tmp_path, clap=object())
    state.models["shared"] = (None, None, "v1")
    idx = _index("abc")
    state.libraries["lib"] = Library("lib", [], state="ready", indexes={"shared": idx})
    monkeypatch.setattr(app, "embed_query", lambda *a: np.array([0.0, 1.0, 0.0], np.float32))
    monkeypatch.setattr(app, "text_scores", lambda *a, **k: np.array([0.1, 0.2, 0.3], np.float32))
    with search._clap_build:  # a warm_text build is running
        out = state.search("lib", "shared", b"rec", "metallic", 2)
    assert out["text_ignored"].startswith("text hints are still being prepared") and out["alpha"] is None
    assert [h["id"] for h in out["results"]] == [1, 0] and out["results"][0]["voice_score"] == 1.0
    assert {"rank", "annotate", "total"} <= set(out["timings"]) and out["ms"] == round(out["timings"]["total"], 1)
    out = state.search("lib", "shared", b"rec", "metallic", 2)  # build finished: the hint is used
    assert "text_ignored" not in out and out["results"][0]["text_score"] == np.float32(0.2)
    idx.text_score_cache.clear()
    idx.clap = ClapAudio(np.ones((3, 2), np.float32), np.arange(3), "v")
    with search._clap_build:  # another library is building, but this one is ready: hints still work
        assert "text_ignored" not in state.search("lib", "shared", b"rec", "wooden", 2)


def test_prepare_query_path_with_and_without_ort(tmp_path, monkeypatch):
    from vocalocate_demo import ort

    model, tcfg = DualEncoder(dim=16, width=4, frames=64).eval(), TrainConfig(frames=64)
    calls = []
    monkeypatch.setattr(ort, "query_encoder", lambda *a: None)
    app._prepare_query_path(model, tcfg, "v", tmp_path)
    assert model.query_encoder is None
    monkeypatch.setattr(ort, "query_encoder", lambda *a: lambda mel: calls.append(mel.shape))
    app._prepare_query_path(model, tcfg, "v", tmp_path)
    assert calls == [(1, 128, 64)]

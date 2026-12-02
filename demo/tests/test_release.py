"""Versioned model releases (release.py) and how the app installs, verifies and rolls them back.

Pins the bugs the release format fixes: a fusion.json outliving the checkpoints it was tuned on, a
retrained checkpoint that kept its label reusing stale library embeddings, and files changed after a
release was made being served without notice.
"""

import json
import subprocess
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from vocalocate_pipeline.config import PipelineConfig
from vocalocate_demo import cli, desktop, experiment, release
from vocalocate_demo import train as T
from vocalocate_demo.app import AppState, serve
from vocalocate_demo.model import DualEncoder
from vocalocate_demo.names import APP_MODELS


def _ckpt(path: Path, version: str | None, seed: int = 0, history=None) -> Path:
    torch.manual_seed(seed)
    extra = {"model_version": version} if version else {}
    if history is not None:
        extra["history"] = history
    T.save(DualEncoder(dim=16, width=4, frames=64), path, T.TrainConfig(frames=64, device="cpu", seed=seed), extra)
    return path


def _folder(root: Path, versions: dict, alpha: dict | None = None, seed: int = 0, bind: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name, version in versions.items():
        _ckpt(root / f"{name}.pt", version, seed)
    if alpha is not None:
        if bind:
            release.write_fusion(root, "clap:fake", alpha)
        else:
            (root / "fusion.json").write_text(json.dumps({"clap": "clap:fake", "alpha": alpha}), encoding="utf-8")
    return root


def _state(home: Path, **kw) -> AppState:
    kw.setdefault("text_auto", False)
    return AppState(PipelineConfig(lake_root=home / "lake", workers=1), desktop.SOURCE, home=home,
                    autostart_dir=home / "fake_startup", **kw)


def _sounds(root: Path, n: int = 5) -> Path:
    root.mkdir(parents=True)
    for i in range(n):
        t = np.arange(16_000) / 32_000
        sf.write(root / f"s{i}.wav", (0.3 * np.sin(2 * np.pi * (220 + 70 * i) * t)).astype(np.float32), 32_000)
    return root


def _wait(cond, timeout=180.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return True
        time.sleep(0.05)
    return False


# -- release.py ---------------------------------------------------------------------------------------------
def test_describe_records_hashes_provenance_and_a_content_addressed_id(tmp_path):
    hist = [{"epoch": 1, "val_mrr": 0.2}, {"epoch": 2, "val_mrr": 0.31}, "not a dict"]
    a = tmp_path / "a"
    a.mkdir()
    _ckpt(a / "shared.pt", "v-shared", history=hist)
    _ckpt(a / "metadata.pt", "v-meta")
    _ckpt(a / "greif.pt", "not served by the app")
    man = release.describe(a, APP_MODELS)
    assert set(man["models"]) == {"shared", "metadata"} and man["fusion"] is None and man["provenance"] == {}
    shared = man["models"]["shared"]
    assert shared["sha256"] == release.sha256(a / "shared.pt") and shared["model_version"] == "v-shared"
    assert shared["val_mrr"] == 0.31 and man["models"]["metadata"]["val_mrr"] is None
    assert shared["preprocessing"] == {"encoder": "cnn", "n_mels": 128, "frames": 64} and shared["seed"] == 0
    assert man["release"].startswith("r-") and len(man["release"]) == 14
    assert release.describe(a, APP_MODELS)["release"] == man["release"]  # same files, same id
    release.write_fusion(a, "clap:fake", {"shared": 0.7})
    assert release.describe(a, APP_MODELS)["release"] != man["release"]  # fusion.json is part of the release


def test_fusion_is_bound_to_the_checkpoints_it_was_tuned_on(tmp_path):
    a = _folder(tmp_path / "a", {"shared": "v1", "metadata": "m1"}, {"shared": 0.7, "excluded": 0.4})
    data = json.loads((a / "fusion.json").read_text(encoding="utf-8"))
    assert set(data["checkpoints"]) == {"shared"}  # excluded.pt is not in the folder
    man = release.describe(a, APP_MODELS)
    assert man["fusion"]["alpha"] == {"shared": 0.7} and man["fusion"]["bound"] is True
    _ckpt(a / "shared.pt", "v1", seed=1)  # retrained, same label
    with pytest.raises(release.ReleaseError, match="tuned on a different shared.pt"):
        release.describe(a, APP_MODELS)
    b = _folder(tmp_path / "b", {"shared": "v1"}, {"shared": 0.6}, bind=False)
    assert release.describe(b, APP_MODELS)["fusion"]["bound"] is False


@pytest.mark.parametrize("content, match", [
    ("{nope", "not a fusion config"),
    ('{"clap": "x"}', "not a fusion config"),
    ('{"alpha": {"shared": 1.5}}', "between 0 and 1"),
    ('{"alpha": {"shared": "x"}}', "not a fusion config"),
])
def test_bad_fusion_files_are_rejected(tmp_path, content, match):
    a = _folder(tmp_path / "a", {"shared": "v1"})
    (a / "fusion.json").write_text(content, encoding="utf-8")
    with pytest.raises(release.ReleaseError, match=match):
        release.describe(a, APP_MODELS)


def test_unusable_checkpoints_are_named(tmp_path):
    a = _folder(tmp_path / "a", {"shared": None})
    with pytest.raises(release.ReleaseError, match=r"shared.pt is not a VocaLocate model checkpoint \(no model_version\)"):
        release.describe(a, APP_MODELS)
    (a / "shared.pt").write_bytes(b"junk")
    with pytest.raises(release.ReleaseError, match="shared.pt is not a VocaLocate model checkpoint"):
        release.describe(a, APP_MODELS)


def test_verify_catches_files_changed_after_the_release_was_made(tmp_path):
    a = _folder(tmp_path / "a", {"shared": "v1"}, {"shared": 0.7})
    man = release.write_manifest(a, APP_MODELS, source="vis", seed=490)
    prov = man["provenance"]
    assert prov["source"] == "vis" and prov["seed"] == 490 and prov["created_at"] and "code_commit" in prov
    assert release.verify(a, APP_MODELS)["provenance"] == prov
    (a / "fusion.json").write_text('{"alpha": {"shared": 0.2}}', encoding="utf-8")
    with pytest.raises(release.ReleaseError, match="fusion.json does not match manifest.json"):
        release.verify(a, APP_MODELS)
    release.write_fusion(a, "clap:fake", {"shared": 0.7})
    release.verify(a, APP_MODELS)
    _ckpt(a / "metadata.pt", "m1")  # a model the release never had
    with pytest.raises(release.ReleaseError, match="metadata.pt does not match manifest.json"):
        release.verify(a, APP_MODELS)


@pytest.mark.parametrize("content", ["{nope", '{"schema": 99}', "[1]"])
def test_unreadable_manifests_are_errors(tmp_path, content):
    (tmp_path / "manifest.json").write_text(content, encoding="utf-8")
    with pytest.raises(release.ReleaseError, match="not a release manifest"):
        release.read_manifest(tmp_path)
    assert release.read_manifest(tmp_path / "missing") is None


def test_refresh_keeps_provenance_and_skips_folders_without_app_models(tmp_path):
    assert release.refresh_manifest(tmp_path, APP_MODELS) is None
    assert release.write_manifest(tmp_path, APP_MODELS) is None and not (tmp_path / "manifest.json").exists()
    a = _folder(tmp_path / "a", {"shared": "v1"})
    fresh = release.refresh_manifest(a, APP_MODELS, source="vis", seed=None)
    assert fresh["provenance"] == {"source": "vis"}  # never the current commit: it may not be the training one
    trained = release.write_manifest(a, APP_MODELS, source="vis")
    release.write_fusion(a, "clap:fake", {"shared": 0.8})
    again = release.refresh_manifest(a, APP_MODELS, source="other")
    assert again["provenance"] == trained["provenance"] and again["fusion"]["alpha"] == {"shared": 0.8}
    assert release.summary(again)["fusion"] == {"clap": "clap:fake", "alpha": {"shared": 0.8}, "bound": True}
    assert release.summary(fresh)["fusion"] is None


def test_stamp_logs_instead_of_failing_a_training_run(tmp_path, caplog):
    a = _folder(tmp_path / "a", {"shared": "v1"}, {"shared": 0.7})
    assert release.stamp(a, APP_MODELS, source="vis")["provenance"]["source"] == "vis"
    _ckpt(a / "shared.pt", "v1", seed=1)  # retrained into the same folder; fusion.json is from the old run
    with caplog.at_level("WARNING"):
        assert release.stamp(a, APP_MODELS, source="vis") is None
    assert "re-run recipe-text" in caplog.text


def test_git_commit(tmp_path, monkeypatch):
    assert release.git_commit(tmp_path) is None  # not a checkout
    monkeypatch.setattr(release.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, "abc\n", ""))
    assert release.git_commit() == "abc"

    def missing(*a, **k):
        raise FileNotFoundError("git")

    monkeypatch.setattr(release.subprocess, "run", missing)
    assert release.git_commit() is None


def test_cache_key():
    assert release.cache_key("vis-recipe-shared-490", "ab" * 32) == "vis-recipe-shared-490@" + "ab" * 6


# -- the app: install, verify, roll back --------------------------------------------------------------------
def _card(ckpt: Path, **extra) -> dict:
    return {"name": "shared", "model_version": "vis-recipe-shared-492", "checkpoint": {"sha256": release.sha256(ckpt)},
            "git_commit": "abc123", "dataset": {"trained_on": "vis", "benchmark": "qvim_dev"},
            "metrics": {"mrr": 0.2823}, **extra}


def _unzip(zip_path: Path, dest: Path) -> Path:
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        zf.extractall(dest)
    assert {n.split("/")[0] for n in names} == {release.BUNDLE}
    return dest / release.BUNDLE


def test_build_bundle_writes_a_verified_deterministic_release_zip(tmp_path):
    ckpt = _ckpt(tmp_path / "shared.pt", "vis-recipe-shared-492", history=[{"epoch": 1, "val_mrr": 0.31}])
    card = tmp_path / "model_card.json"
    card.write_text(json.dumps(_card(ckpt)), encoding="utf-8")
    man = release.build_bundle(ckpt, tmp_path / "out" / "a.zip", model_card=card)
    again = release.build_bundle(ckpt, tmp_path / "b.zip", model_card=card)
    assert (tmp_path / "out" / "a.zip").read_bytes() == (tmp_path / "b.zip").read_bytes() and again == man
    folder = _unzip(tmp_path / "out" / "a.zip", tmp_path / "x")
    assert sorted(p.name for p in folder.iterdir()) == ["README.md", "fusion.json", "manifest.json",
                                                        "model_card.json", "shared.pt"]
    assert release.verify(folder, APP_MODELS) == man
    assert man["provenance"] == {"source": "vis", "code_commit": "abc123", "model_version": "vis-recipe-shared-492"}
    fusion = man["fusion"]
    assert (fusion["clap"], fusion["alpha"], fusion["bound"]) == ("laion/clap-htsat-unfused", {"shared": 0.5}, True)
    readme = (folder / "README.md").read_text(encoding="utf-8")
    for text in (man["release"], release.sha256(ckpt), man["fusion"]["sha256"], "vis-recipe-shared-492",
                 "validation MRR 0.3100", "alpha (shared 0.5)", "benchmark MRR (qvim_dev): 0.2823",
                 release.ATTRIBUTION):
        assert text in readme


def test_build_bundle_without_a_model_card(tmp_path):
    ckpt = _ckpt(tmp_path / "anything.pt", "v-meta")
    man = release.build_bundle(ckpt, tmp_path / "m.zip", name="metadata", alpha=0.7, clap="clap:fake", source="vis")
    folder = _unzip(tmp_path / "m.zip", tmp_path / "x")
    assert not (folder / "model_card.json").exists() and (folder / "metadata.pt").is_file()
    assert man["provenance"] == {"source": "vis"} and man["fusion"]["alpha"] == {"metadata": 0.7}
    readme = (folder / "README.md").read_text(encoding="utf-8")
    assert "validation MRR n/a" in readme and "benchmark MRR" not in readme
    # A card without benchmark metrics: no benchmark line, and its source is used unless one is given.
    card = tmp_path / "card.json"
    card.write_text(json.dumps(_card(ckpt, name="retrieval", metrics={})), encoding="utf-8")
    man = release.build_bundle(ckpt, tmp_path / "r.zip", model_card=card, source="other")
    assert list(man["models"]) == ["retrieval"] and man["provenance"]["source"] == "other"
    assert "benchmark MRR" not in (_unzip(tmp_path / "r.zip", tmp_path / "y") / "README.md").read_text(encoding="utf-8")


def test_build_bundle_refusals(tmp_path):
    ckpt = _ckpt(tmp_path / "shared.pt", "v1")
    bench = tmp_path / "shared.benchsel.pt"
    bench.write_bytes(ckpt.read_bytes())
    other = _ckpt(tmp_path / "other.pt", "v1", seed=1)
    card = tmp_path / "card.json"
    card.write_text(json.dumps(_card(other)), encoding="utf-8")
    bad_card = tmp_path / "bad.json"
    bad_card.write_text("[1]", encoding="utf-8")
    with pytest.raises(release.ReleaseError, match="scored best on the benchmark"):
        release.build_bundle(bench, tmp_path / "o.zip")
    with pytest.raises(release.ReleaseError, match="SHA-256 differs"):
        release.build_bundle(ckpt, tmp_path / "o.zip", model_card=card)
    with pytest.raises(release.ReleaseError, match="not a model card"):
        release.build_bundle(ckpt, tmp_path / "o.zip", model_card=bad_card)
    with pytest.raises(release.ReleaseError, match="not a model the app serves"):
        release.build_bundle(ckpt, tmp_path / "o.zip", name="greif")
    assert not (tmp_path / "o.zip").exists()


def test_import_installs_an_immutable_release(tmp_path, monkeypatch):
    state = _state(tmp_path / "home")
    monkeypatch.setattr(state, "_queue_index", lambda lib: None)
    res = state.import_models(str(_folder(tmp_path / "v1", {"shared": "s1", "metadata": "m1"}, {"shared": 0.7})))
    rid = res["release"]["release"]
    installed = state.models_dir
    assert (installed / "releases" / rid / "shared.pt").is_file()
    assert release.verify(installed / "releases" / rid, APP_MODELS)["release"] == rid
    assert state.alphas == {"shared": 0.7} and state.fusion_note == ""
    info = state.release_info()
    assert info["active"]["release"] == rid and info["active"]["modified"] is False
    assert [r["release"] for r in info["releases"]] == [rid] and info["rollback"] is False
    assert state.status()["release"] == rid
    _ckpt(installed / "metadata.pt", "m1", seed=3)  # someone replaced a served file
    assert state.release_info()["active"]["modified"] is True


def test_a_release_without_fusion_json_drops_the_old_alpha_and_missing_models(tmp_path, monkeypatch):
    state = _state(tmp_path / "home")
    monkeypatch.setattr(state, "_queue_index", lambda lib: None)
    state.import_models(str(_folder(tmp_path / "v1", {"shared": "s1", "metadata": "m1"}, {"shared": 0.7})))
    lib = state.add_library("sfx", [str(_sounds(tmp_path / "sfx"))])
    lib.indexes["metadata"] = "an index of a model the new release does not have"
    state.import_models(str(_folder(tmp_path / "v2", {"shared": "s2"}, seed=1)))
    assert "metadata" not in lib.indexes
    assert state.alphas == {} and not (state.models_dir / "fusion.json").exists()
    assert state.available_models() == ["shared"] and state.model("shared")[2].startswith("s2@")


def test_retrained_checkpoint_with_the_same_label_gets_a_new_cache_key(tmp_path, monkeypatch):
    state = _state(tmp_path / "home")
    queued = []
    monkeypatch.setattr(state, "_queue_index", queued.append)
    state.import_models(str(_folder(tmp_path / "v1", {"shared": "same-label"})))
    first = state.model("shared")[2]
    lib = state.add_library("sfx", [str(_sounds(tmp_path / "sfx"))])
    lib.indexes["shared"] = "built with the first weights"
    queued.clear()
    state.import_models(str(_folder(tmp_path / "v2", {"shared": "same-label"}, seed=1)))
    assert state.model("shared")[2] != first and first.startswith("same-label@")
    assert lib.indexes == {} and [q.name for q in queued] == ["sfx"]


def test_rollback_restores_the_previous_release_from_cached_embeddings(tmp_path):
    state = _state(tmp_path / "home")
    v1 = state.import_models(str(_folder(tmp_path / "v1", {"shared": "s1"}, {"shared": 0.7})))["release"]["release"]
    lib = state.add_library("sfx", [str(_sounds(tmp_path / "sfx"))])
    assert _wait(lambda: state.libraries["sfx"].state == "ready"), state.libraries["sfx"].message
    v2 = state.import_models(str(_folder(tmp_path / "v2", {"shared": "s2"}, seed=1)))["release"]["release"]
    assert _wait(lambda: "shared" in state.libraries["sfx"].indexes and state.libraries["sfx"].state == "ready")
    assert state.release_info()["rollback"] is True

    lib = state.libraries["sfx"]
    rescans = []
    state.rescan = lambda name: rescans.append(name)
    res = state.rollback()
    assert res["release"]["release"] == v1 and state.alphas == {"shared": 0.7}
    assert lib.indexes["shared"].n_embedded == 0 and rescans == []  # attached from the cache, no re-embedding
    assert state.rollback()["release"]["release"] == v2  # rolling back again is "redo"
    assert state.rollback(v1)["release"]["release"] == v1
    assert [h["release"] for h in state._history()] == [v1, v2, v1, v2, v1]


def test_rollback_refusals(tmp_path, monkeypatch):
    state = _state(tmp_path / "home")
    monkeypatch.setattr(state, "_queue_index", lambda lib: None)
    with pytest.raises(ValueError, match="no earlier model release"):
        state.rollback()
    v1 = state.import_models(str(_folder(tmp_path / "v1", {"shared": "s1"})))["release"]["release"]
    with pytest.raises(ValueError, match="no earlier model release"):
        state.rollback()
    for bad in ("r-000000000000", "../v1", ".r-x"):
        with pytest.raises(KeyError, match="unknown model release"):
            state.rollback(bad)
    state.import_models(str(_folder(tmp_path / "v2", {"shared": "s2"}, seed=1)))
    _ckpt(state.models_dir / "releases" / v1 / "shared.pt", "s1", seed=5)  # the kept copy was tampered with
    with pytest.raises(release.ReleaseError, match="changed after the release was made"):
        state.rollback(v1)
    explicit = AppState(PipelineConfig(lake_root=tmp_path / "lake2"), "x", models=tmp_path / "v1", text_auto=False)
    with pytest.raises(ValueError, match="does not change them"):
        explicit.rollback()


def test_only_the_most_recent_releases_are_kept(tmp_path, monkeypatch):
    state = _state(tmp_path / "home")
    monkeypatch.setattr(state, "_queue_index", lambda lib: None)
    state.KEEP_RELEASES = 2
    ids = [state.import_models(str(_folder(tmp_path / f"v{i}", {"shared": f"s{i}"}, seed=i)))["release"]["release"]
           for i in range(3)]
    kept = sorted(p.name for p in (state.models_dir / "releases").iterdir() if p.is_dir())
    assert kept == sorted(ids[1:])


def test_a_failed_install_leaves_no_staging_and_keeps_the_served_release(tmp_path, monkeypatch):
    state = _state(tmp_path / "home")
    monkeypatch.setattr(state, "_queue_index", lambda lib: None)
    v1 = state.import_models(str(_folder(tmp_path / "v1", {"shared": "s1"})))["release"]["release"]
    bad = tmp_path / "bad"
    bad.mkdir()
    # Loads with weights_only and has a label, but does not build a model.
    torch.save({"model_version": "x", "hparams": {"nope": 1}, "train": {}, "state": {}}, bad / "shared.pt")
    leftover = state.models_dir / "releases" / f".{release.describe(bad, APP_MODELS)['release']}.staging"
    leftover.mkdir()  # an earlier crash
    with pytest.raises(release.ReleaseError, match="shared.pt is not a VocaLocate model checkpoint"):
        state.import_models(str(bad))
    assert not leftover.exists() and state.release_info()["active"]["release"] == v1


def test_reimporting_the_installed_folder_records_it_as_a_release(tmp_path, monkeypatch):
    state = _state(tmp_path / "home")
    monkeypatch.setattr(state, "_queue_index", lambda lib: None)
    _folder(state.models_dir, {"shared": "dropped-in-by-hand"})
    res = state.import_models(str(state.models_dir))
    assert res["release"]["models"]["shared"]["model_version"] == "dropped-in-by-hand"
    assert state.release_info()["active"]["modified"] is False


def test_alpha_is_withheld_when_the_files_or_clap_do_not_match(tmp_path):
    folder = tmp_path / "lake" / "models" / desktop.SOURCE
    _folder(folder, {"shared": "s1", "metadata": "m1"}, {"shared": 0.7, "metadata": 0.6})
    assert _state(tmp_path).alphas == {"shared": 0.7, "metadata": 0.6}
    _ckpt(folder / "shared.pt", "s1", seed=9)  # retrained after fusion.json was written
    state = _state(tmp_path)
    assert state.alphas == {"metadata": 0.6} and "different shared.pt" in state.fusion_note
    state.clap = type("Clap", (), {"version": "clap:laion/other"})()
    assert state._read_alphas() == {} and "tuned with clap:fake" in state.fusion_note
    (folder / "fusion.json").write_text("{bad", encoding="utf-8")
    assert state._read_alphas() == {} and "not a fusion config" in state.fusion_note


def test_release_bookkeeping_survives_damaged_files(tmp_path, monkeypatch):
    state = _state(tmp_path / "home")
    monkeypatch.setattr(state, "_queue_index", lambda lib: None)
    assert state.release_info() == {"active": None, "fusion_note": "", "releases": [], "rollback": False}
    state.import_models(str(_folder(tmp_path / "v1", {"shared": "s1"})))
    store = state.models_dir / "releases"
    (store / "r-ffffffffffff").mkdir()
    (store / "r-ffffffffffff" / "manifest.json").write_text("{bad", encoding="utf-8")
    (store / "notes").mkdir()
    assert len(state.release_info()["releases"]) == 1
    (store / "history.json").write_text('{"not": "a list"}', encoding="utf-8")
    assert state._history() == []
    (store / "history.json").write_text("{bad", encoding="utf-8")
    assert state._history() == []
    (state.models_dir / "manifest.json").write_text("{bad", encoding="utf-8")
    assert state._current_release() is None and state.release_info()["active"] is None
    assert state._digest("random") is None


# -- HTTP ---------------------------------------------------------------------------------------------------
def _call(base, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_release_routes(tmp_path, monkeypatch):
    state = _state(tmp_path / "home")
    monkeypatch.setattr(state, "_queue_index", lambda lib: None)
    server = serve(state, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        v1 = _call(base, "/api/models/import", {"path": str(_folder(tmp_path / "v1", {"shared": "s1"}))})[1]
        _call(base, "/api/models/import", {"path": str(_folder(tmp_path / "v2", {"shared": "s2"}, seed=1))})
        code, info = _call(base, "/api/models/releases")
        assert code == 200 and len(info["releases"]) == 2 and info["rollback"] is True
        code, out = _call(base, "/api/models/rollback", {})
        assert code == 200 and out["release"]["release"] == v1["release"]["release"]
        assert _call(base, "/api/models/rollback", {"release": "r-000000000000"})[0] == 400
    finally:
        server.shutdown()


# -- CLI ----------------------------------------------------------------------------------------------------
def test_cli_release(tmp_path, capsys):
    a = _folder(tmp_path / "a", {"shared": "s1"}, {"shared": 0.7})
    assert cli.main(["release", str(a), "--write", "--source", "vis"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["models"]["shared"]["model_version"] == "s1" and out["provenance"] == {"source": "vis"}
    assert cli.main(["release", str(a)]) == 0
    (a / "fusion.json").write_text('{"alpha": {"shared": 0.1}}', encoding="utf-8")
    assert cli.main(["release", str(a)]) == 1
    assert "does not match manifest.json" in capsys.readouterr().err
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cli.main(["release", str(empty)]) == 1
    assert cli.main(["release", str(empty), "--write"]) == 1
    assert "no app models" in capsys.readouterr().err


# -- training side ------------------------------------------------------------------------------------------
def test_recipe_text_writes_a_bound_fusion_json_and_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "load_dataset", lambda cfg, sources: None)
    tuned = _folder(tmp_path / "recipe-490", {"shared": "vis-recipe-shared-490"})
    no_hints = _folder(tmp_path / "recipe-491", {"shared": "vis-recipe-shared-491"}, seed=1)
    results = {tuned: {"clap": "clap:fake", "models": {"shared": {"alpha": 0.6}}}, no_hints: {"clap": "clap:fake", "models": {}}}
    monkeypatch.setattr(experiment, "run_text_branch", lambda cfg, source, ds, models, tcfg, clap: results.pop(
        next(d for d in results)))
    experiment.run_recipe_text_branch(PipelineConfig(lake_root=tmp_path / "lake"), "vis", [tuned, no_hints], None,
                                      names=["shared"], device="cpu")
    man = release.verify(tuned, APP_MODELS)
    assert man["fusion"]["alpha"] == {"shared": 0.6} and man["fusion"]["bound"] and man["provenance"] == {"source": "vis"}
    assert not (no_hints / "fusion.json").exists() and not (no_hints / "manifest.json").exists()

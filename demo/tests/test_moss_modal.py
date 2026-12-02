"""Offline tests for the Modal MOSS runner; no Modal account or GPU is used."""

import importlib.util
import io
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf


def _load_modal(monkeypatch, *, source_exists=True):
    class Image:
        calls = []

        @classmethod
        def debian_slim(cls, **kwargs):
            cls.calls.append(("debian_slim", kwargs))
            return cls()

        def _step(self, name, *args, **kwargs):
            self.calls.append((name, args, kwargs))
            return self

        apt_install = lambda self, *args, **kwargs: self._step("apt_install", *args, **kwargs)
        run_commands = lambda self, *args, **kwargs: self._step("run_commands", *args, **kwargs)
        pip_install = lambda self, *args, **kwargs: self._step("pip_install", *args, **kwargs)
        run_function = lambda self, *args, **kwargs: self._step("run_function", *args, **kwargs)
        add_local_dir = lambda self, *args, **kwargs: self._step("add_local_dir", *args, **kwargs)

    class App:
        def __init__(self, name, image):
            self.name, self.image = name, image

        def cls(self, **_kwargs):
            return lambda value: value

        def local_entrypoint(self):
            return lambda value: value

    fake_modal = types.SimpleNamespace(
        Image=Image,
        App=App,
        enter=lambda: (lambda value: value),
        method=lambda: (lambda value: value),
    )
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    path = Path(__file__).parents[1] / "modal" / "moss_modal.py"
    target = path.parents[1] / "src" / "vocalocate_demo" / "fusion_calibration" / "moss.py"
    if not source_exists:
        original_is_file = Path.is_file
        monkeypatch.setattr(Path, "is_file", lambda candidate: False if candidate == target else original_is_file(candidate))
    spec = importlib.util.spec_from_file_location("vocalocate_moss_modal_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, Image


def _wav_bytes(sample_rate=8_000, seconds=0.1, channels=2):
    samples = np.zeros((int(sample_rate * seconds), channels), dtype=np.float32)
    stream = io.BytesIO()
    sf.write(stream, samples, sample_rate, format="WAV")
    return stream.getvalue()


def test_modal_image_pins_source_and_model_and_downloads_model(monkeypatch):
    module, image = _load_modal(monkeypatch)
    calls = []
    fake_hub = types.SimpleNamespace(snapshot_download=lambda *a, **kw: calls.append((a, kw)))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    module._download()

    assert calls == [((module.MODEL_ID,), {"revision": module.MODEL_REVISION})]
    command_calls = [entry for entry in image.calls if entry[0] == "run_commands"]
    assert module.MOSS_SOURCE_REVISION in command_calls[0][1][0]
    assert module.SOURCE_DIR.name == "vocalocate_demo"
    assert module.MOSS_SOURCE_REVISION == "66326e6e0db34f036c86a76ba005efa4830c69dd"


def test_modal_load_uses_pinned_package_and_records_runtime(monkeypatch):
    module, _ = _load_modal(monkeypatch)
    events = []

    class FakeMoss:
        @staticmethod
        def load_prompt():
            return "prompt"

        @staticmethod
        def load_runtime(*args, **kwargs):
            events.append((args, kwargs))
            return "model", "processor", "torch"

    package = types.ModuleType("vocalocate_demo.fusion_calibration.moss")
    package.load_prompt = FakeMoss.load_prompt
    package.load_runtime = FakeMoss.load_runtime
    monkeypatch.setitem(sys.modules, "vocalocate_demo.fusion_calibration.moss", package)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    import vocalocate_demo.fusion_calibration as fusion_package
    monkeypatch.setattr(fusion_package, "moss", package, raising=False)
    monkeypatch.setattr(os, "chdir", lambda _path: None)

    annotator = module.Annotator.__new__(module.Annotator)
    annotator.load()

    assert events == [((module.MODEL_ID, "cuda"), {"revision": module.MODEL_REVISION})]
    assert annotator.git == module.MOSS_SOURCE_REVISION
    assert annotator.runtime_versions["soundfile"]
    assert "transformers" in annotator.runtime_versions


def test_modal_annotation_decodes_resamples_batches_and_records_failures(monkeypatch, capsys):
    module, _ = _load_modal(monkeypatch)
    received = []

    class Moss:
        @staticmethod
        def annotate_audio(wav, prompt, model, processor, torch):
            received.append((wav, prompt, model, processor, torch))
            return {"status": "success", "tags": ["quiet"]}

    class Processor:
        class config:
            mel_sr = 16_000

    annotator = module.Annotator.__new__(module.Annotator)
    annotator.processor = Processor()
    annotator.prompt, annotator.model, annotator.torch = "p", "m", "t"
    annotator.moss, annotator.git = Moss, module.MOSS_SOURCE_REVISION
    annotator.runtime_versions = {"torch": "fixture"}

    records = annotator.annotate([("ok", _wav_bytes()), ("bad", b"not audio")])

    assert records[0]["status"] == "success"
    assert records[0]["sample_rate"] == 16_000
    assert records[0]["duration_sec"] == 0.1
    assert records[0]["runtime_versions"] == {"torch": "fixture"}
    assert records[0]["moss_code"] == module.MOSS_SOURCE_REVISION
    assert len(received[0][0]) == 1_600
    assert records[1]["status"] == "fail"
    assert "RuntimeError" in records[1]["error"] or "LibsndfileError" in records[1]["error"]
    assert "ok: success" in capsys.readouterr().out


def test_modal_annotation_handles_empty_audio_and_same_rate(monkeypatch):
    module, _ = _load_modal(monkeypatch)
    fake_soundfile = types.SimpleNamespace(read=lambda *_a, **_k: (np.zeros((0, 1)), 16_000))
    monkeypatch.setitem(sys.modules, "soundfile", fake_soundfile)
    annotator = module.Annotator.__new__(module.Annotator)
    annotator.processor = types.SimpleNamespace(config=types.SimpleNamespace(mel_sr=16_000))
    annotator.moss = types.SimpleNamespace(annotate_audio=lambda *_a: {"status": "success", "tags": []})
    annotator.prompt = annotator.model = annotator.torch = "fixture"
    annotator.git, annotator.runtime_versions = "rev", {}

    result = annotator.annotate([("empty", b"empty")])[0]

    assert result["status"] == "fail"
    assert "Empty audio" in result["error"]


def test_references_rebases_foreign_paths_and_closes_database(monkeypatch, tmp_path):
    module, _ = _load_modal(monkeypatch)
    calls = []

    class Connection:
        def execute(self, query):
            calls.append(query)
            return self

        def fetchall(self):
            return [
                ("abs", str(tmp_path / "silver" / "audio" / "exists.wav")),
                ("win", r"C:\old\runs\lake\silver\audio\win.wav"),
                ("rel", r"runs\lake\silver\audio\rel.wav"),
                ("plain-relative", r"recordings\plain.wav"),
            ]

        def close(self):
            calls.append("closed")

    fake_duckdb = types.SimpleNamespace(connect=lambda *a, **k: Connection())
    monkeypatch.setitem(sys.modules, "duckdb", fake_duckdb)
    lake = tmp_path / "lake"
    absolute = tmp_path / "silver" / "audio" / "exists.wav"
    absolute.parent.mkdir(parents=True)
    absolute.touch()

    rows = module._references(lake)

    assert rows[0][1] == absolute
    assert rows[1][1] == lake / "silver" / "audio" / "win.wav"
    assert rows[2][1] == lake / "silver" / "audio" / "rel.wav"
    assert rows[3][1] == lake.parent / "recordings" / "plain.wav"
    assert calls[-1] == "closed"
    assert "qvim_dev" in calls[0] and "qvim_eval" in calls[0]


def test_modal_entrypoint_batches_limits_and_writes_metadata(monkeypatch, tmp_path, capsys):
    module, _ = _load_modal(monkeypatch)
    audio_paths = []
    for name in ("a.wav", "b.wav", "c.wav"):
        path = tmp_path / name
        path.write_bytes(name.encode())
        audio_paths.append((name, path))
    monkeypatch.setattr(module, "_references", lambda _lake: audio_paths)
    batches_seen = []

    class Mapper:
        def map(self, batches):
            batches_seen.extend(batches)
            return [[{"group_key": key, "status": "success", "tags": ["tag"]} for key, _ in batch]
                    for batch in batches]

    monkeypatch.setattr(module, "Annotator", lambda: types.SimpleNamespace(annotate=Mapper()))
    out = tmp_path / "out.json"

    module.main(str(tmp_path), str(out), limit=2, batch=1)
    result = json.loads(out.read_text())

    assert len(batches_seen) == 2
    assert [len(batch) for batch in batches_seen] == [1, 1]
    assert result["n"] == 2 and result["n_failed"] == 0
    assert result["moss_source_revision"] == module.MOSS_SOURCE_REVISION
    assert result["model_revision"] == module.MODEL_REVISION
    assert result["generation_settings"]["do_sample"] is False
    assert result["prompt_sha256"]
    assert "2 sounds, 0 failed" in capsys.readouterr().out

    monkeypatch.setattr(module, "_references", lambda _lake: [])
    empty_out = tmp_path / "empty.json"
    module.main(str(tmp_path), str(empty_out), limit=0, batch=3)
    empty_result = json.loads(empty_out.read_text())
    assert empty_result["n"] == 0 and empty_result["runtime_versions"] == {}
    assert "0 reference sounds in 0 batches" in capsys.readouterr().out

    for kwargs in ({"limit": -1}, {"batch": 0}):
        try:
            module.main(str(tmp_path), str(out), **kwargs)
        except ValueError as exc:
            assert "nonnegative" in str(exc) or "positive" in str(exc)
        else:
            raise AssertionError("invalid Modal run settings should fail")


def test_modal_skips_missing_local_source_mount(monkeypatch):
    with monkeypatch.context() as scoped:
        module, image = _load_modal(scoped, source_exists=False)
        assert module.app.name == "vocalocate-moss-tags"
        assert all(call[0] != "add_local_dir" for call in image.calls)

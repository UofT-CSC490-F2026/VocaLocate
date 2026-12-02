"""Deterministic unit coverage for the offline QVIM hint/calibration helpers."""

import contextlib
import csv
import importlib.metadata
import json
import runpy
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from vocalocate_demo.fusion_calibration import build_qvim_hints as hints
from vocalocate_demo.fusion_calibration import moss, qvim_calibration_manifests as manifests
from vocalocate_demo.fusion_calibration import summarize_qvim_calibration as summary


def test_moss_prompt_parser_and_tags_cover_formats(tmp_path):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("  full prompt  ", encoding="utf-8")
    assert moss.load_prompt(prompt) == "full prompt"
    assert moss.load_prompt(text="inline") == "inline"
    assert moss.load_prompt() == moss.DEFAULT_PROMPT_FILE.read_text().strip()
    with pytest.raises(ValueError, match="Choose a prompt"):
        moss.load_prompt(prompt, text="inline")
    with pytest.raises(ValueError, match="must not be empty"):
        moss.load_prompt(text="  ")

    assert moss._keyword_field_text("Acoustic Keywords: loud, sharp") == "loud, sharp"
    assert moss._keyword_field_text("**Acoustic Keywords**:\n- Loud\n2. Sharp\n\nOther: ignored") == "Loud\nSharp"
    assert moss._keyword_field_text("Acoustic Keywords:\n\n- loud") == "loud"
    assert moss._keyword_field_text("Acoustic Keywords:\n- loud\nOther field") == "loud"
    assert moss._keyword_field_text("No annotation") is None
    assert moss.split_tags("- Loud; sharp,LOUD; unknown; n/a; thud_impact.") == ["loud", "sharp", "thud impact"]

    parsed = moss.parse_annotation("Acoustic Keywords: loud, sharp, brief, metallic, hollow, booming")
    assert parsed["tags"] == ["loud", "sharp", "brief", "metallic", "hollow"]
    assert "warning" in parsed
    too_long = moss.parse_annotation("Acoustic Keywords: one two three four five six seven")
    assert too_long["status"] == "fail" and "error" in too_long
    no_tags = moss.parse_annotation("Acoustic Keywords: unknown")
    assert no_tags["status"] == "fail"
    assert moss.parse_annotation("Acoustic Keywords: low-pitched") ["tags"] == ["low-pitched"]


def test_moss_collection_device_auth_and_runtime_pins(tmp_path, monkeypatch):
    folder = tmp_path / "audio"
    folder.mkdir()
    for name in ("b.wav", "a.FLAC", "ignore.txt"):
        (folder / name).write_bytes(b"x")
    assert [path.name for path in moss.collect_audio(folder)] == ["a.FLAC", "b.wav"]
    with pytest.raises(ValueError, match="Not an input folder"):
        moss.collect_audio(folder / "missing")

    def fake_torch(cuda=False, mps=False):
        return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda),
                               backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)))

    assert moss.select_device(fake_torch(cuda=True), "auto") == "cuda"
    assert moss.select_device(fake_torch(mps=True), "auto") == "mps"
    assert moss.select_device(fake_torch(), "auto") == "cpu"
    assert moss.select_device(fake_torch(mps=True), "mps") == "mps"
    with pytest.raises(ValueError, match="unavailable"):
        moss.select_device(fake_torch(), "cuda")

    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert moss.huggingface_auth_kwargs() == {}
    monkeypatch.setenv("HF_TOKEN", "secret-token")
    assert moss.huggingface_auth_kwargs() == {"token": "secret-token"}
    monkeypatch.setenv("HF_TOKEN", "  ")
    assert moss.huggingface_auth_kwargs() == {}

    calls = []
    class Model:
        @classmethod
        def from_pretrained(cls, model, **kwargs):
            calls.append(("model", model, kwargs))
            return cls()

        def eval(self):
            return self

    class Processor:
        @classmethod
        def from_pretrained(cls, model, **kwargs):
            calls.append(("processor", model, kwargs))
            return cls()

    torch = types.ModuleType("torch")
    torch.float32 = "float32"
    torch.cuda = SimpleNamespace(is_available=lambda: False)
    torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", torch)
    src = types.ModuleType("src")
    src.__path__ = []
    modeling = types.ModuleType("src.modeling_moss_audio")
    modeling.MossAudioModel = Model
    processing = types.ModuleType("src.processing_moss_audio")
    processing.MossAudioProcessor = Processor
    monkeypatch.setitem(sys.modules, "src", src)
    monkeypatch.setitem(sys.modules, "src.modeling_moss_audio", modeling)
    monkeypatch.setitem(sys.modules, "src.processing_moss_audio", processing)

    model, processor, returned_torch = moss.load_runtime(moss.MODEL_ID, "cpu")
    assert isinstance(model, Model) and isinstance(processor, Processor) and returned_torch is torch
    assert calls[0][2]["revision"] == moss.MODEL_REVISION
    assert calls[1][2]["revision"] == moss.MODEL_REVISION
    calls.clear()
    moss.load_runtime("org/custom-moss", "cpu")
    assert all("revision" not in call[2] for call in calls)
    calls.clear()
    moss.load_runtime("org/custom-moss", "cpu", revision="custom-commit")
    assert all(call[2]["revision"] == "custom-commit" for call in calls)
    monkeypatch.delitem(sys.modules, "src.processing_moss_audio")
    with pytest.raises(ImportError, match="MOSS-Audio or its runtime dependencies"):
        moss.load_runtime(moss.MODEL_ID, "cpu")


class _InputBatch(dict):
    def to(self, device):
        self["device"] = device
        return self


def test_moss_generation_and_audio_annotation(monkeypatch, tmp_path):
    class Tensor:
        def to(self, dtype):
            self.target_dtype = dtype
            return self

    class Processor:
        audio_token_id = 9
        config = SimpleNamespace(mel_sr=100)
        data_none = False

        def __call__(self, **kwargs):
            self.kwargs = kwargs
            return _InputBatch({"input_ids": np.array([[1, 9]]),
                                "audio_data": None if self.data_none else Tensor()})

        def decode(self, tokens, skip_special_tokens):
            assert skip_special_tokens is True
            return " decoded response "

    class Model:
        device, dtype = "cpu", "f32"

        def generate(self, **kwargs):
            self.kwargs = kwargs
            return np.array([[1, 9, 3, 4]])

    torch = types.SimpleNamespace(inference_mode=contextlib.nullcontext)
    processor, model = Processor(), Model()
    assert moss.generate_response("prompt", model, processor, torch, audio=np.array([0.2])) == "decoded response"
    assert processor.kwargs["audios"][0].shape == (1,)
    assert model.kwargs["audio_data"].target_dtype == "f32"
    assert np.array_equal(model.kwargs["audio_input_mask"], np.array([[False, True]]))
    assert moss.generate_response("prompt", model, processor, torch) == "decoded response"
    assert "audios" not in processor.kwargs
    processor.data_none = True
    assert moss.generate_response("prompt", model, processor, torch) == "decoded response"

    monkeypatch.setattr(moss, "generate_response", lambda *_args, **_kwargs: "Acoustic Keywords: sharp, metallic")
    annotation = moss.annotate_audio(np.zeros(10), "p", model, processor, torch)
    assert annotation["raw_model_output"] == "Acoustic Keywords: sharp, metallic"
    assert annotation["tags"] == ["sharp", "metallic"]

    audio_io = types.ModuleType("src.audio_io")
    loaded = []
    audio_io.load_audio = lambda path, sample_rate: loaded.append((path, sample_rate)) or np.zeros(200)
    src = types.ModuleType("src")
    src.__path__ = []
    monkeypatch.setitem(sys.modules, "src", src)
    monkeypatch.setitem(sys.modules, "src.audio_io", audio_io)
    monkeypatch.setattr(moss, "annotate_audio", lambda wav, *_args: {"status": "success", "tags": [str(len(wav))]})
    result = moss.generate_annotation(tmp_path / "clip.wav", "p", 0.5, model, processor, torch)
    assert result["tags"] == ["50"]
    assert result["duration_sec"] == 2.0 and result["analyzed_sec"] == 0.5
    assert loaded == [(str(tmp_path / "clip.wav"), 100)]
    monkeypatch.setattr(audio_io, "load_audio", lambda *_a, **_k: np.array([]))
    with pytest.raises(ValueError, match="Empty audio"):
        moss.generate_annotation(tmp_path / "empty.wav", "p", None, model, processor, torch)


def test_moss_cli_success_failures_and_errors(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "inputs"
    folder.mkdir()
    (folder / "good.wav").write_bytes(b"x")
    (folder / "zbad.mp3").write_bytes(b"x")
    monkeypatch.setattr(moss, "load_runtime", lambda *args, **kwargs: ("model", "processor", "torch"))
    calls = []

    def annotate(path, _prompt, seconds, *_runtime):
        calls.append((path.name, seconds))
        if path.name == "zbad.mp3":
            raise OSError("decode failed")
        return {"status": "success", "tags": ["metal"]}

    monkeypatch.setattr(moss, "generate_annotation", annotate)
    common = [str(folder), "--device", "cpu", "--prompt", "test", "--max-seconds", "2"]
    assert moss.main(common) == 1
    out = capsys.readouterr().out
    assert "good.wav: success" in out and "zbad.mp3: fail" in out and "decode failed" in out
    assert {name for name, _seconds in calls} == {"zbad.mp3", "good.wav"}
    calls.clear()
    assert moss.main([*common, "--limit", "1"]) == 0
    assert len(calls) == 1
    with pytest.raises(SystemExit):
        moss.main([str(folder), "--max-seconds", "nan"])
    with pytest.raises(SystemExit):
        moss.main([str(folder), "--html-report", "out.html"])
    empty = tmp_path / "empty"
    empty.mkdir()
    assert moss.main([str(empty)]) == 2
    assert "No supported audio files" in capsys.readouterr().err
    assert moss.main([str(folder / "missing")]) == 2
    with monkeypatch.context() as scoped:
        scoped.setattr(sys, "argv", [str(moss.__file__), str(empty)])
        with pytest.raises(SystemExit):
            runpy.run_path(str(moss.__file__), run_name="__main__")


def test_hint_literal_parse_and_writer_are_deterministic(monkeypatch):
    assert hints._words("b xzz 7") == []
    assert hints._words("PAPRRip11_PSE-brightNoise") == ["bright", "noise"]
    cls, phrase = hints.literal_fields("CarHorn", "qvim_eval:CarHorn/CAR_Horn_Blast_02.wav")
    assert cls == "car horn" and phrase == "horn blast"
    assert hints.literal_hints("Bell", "qvim_dev:Bell/metal_ring.wav") == {
        "class": "bell", "class_filename": "bell metal ring",
    }
    assert hints.parse('noise {"combined_text_hint":"A clear metallic ring."}') == {
        "literal_description": "", "combined_text_hint": "A clear metallic ring.",
    }
    for reply in ("nothing", "{broken}", "[]", '{"combined_text_hint":""}',
                  '{"combined_text_hint":"' + "word " * 41 + '"}'):
        assert hints.parse(reply) is None

    calls = []
    class Tokenizer:
        padding_side = None
        pad_token_id, eos_token_id = 0, 2

        def apply_chat_template(self, msgs, **kwargs):
            calls.append(("template", msgs, kwargs))
            return "chat"

        def __call__(self, prompts, **kwargs):
            calls.append(("tokenize", prompts, kwargs))
            return _InputBatch({"input_ids": np.ones((len(prompts), 3), dtype=np.int64)})

        def batch_decode(self, output, **kwargs):
            return [" generated " for _ in output]

    class Model:
        def to(self, device):
            self.device = device
            return self

        def eval(self):
            return self

        def generate(self, **kwargs):
            calls.append(("generate", kwargs))
            return np.ones((len(kwargs["input_ids"]), 4), dtype=np.int64)

    tokenizer = Tokenizer()
    class AutoTokenizer:
        @staticmethod
        def from_pretrained(model, **kwargs):
            calls.append(("tokenizer_load", model, kwargs))
            return tokenizer

    class AutoModel:
        @staticmethod
        def from_pretrained(model, **kwargs):
            calls.append(("model_load", model, kwargs))
            return Model()

    fake_torch = types.ModuleType("torch")
    fake_torch.float16, fake_torch.float32 = "f16", "f32"
    fake_torch.no_grad = contextlib.nullcontext
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = AutoTokenizer
    fake_transformers.AutoModelForCausalLM = AutoModel
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    writer = hints.Writer(hints.QWEN_MODEL_ID, "cuda")
    assert writer.model_revision == hints.QWEN_REVISION
    assert calls[0][2]["revision"] == hints.QWEN_REVISION
    assert calls[1][2]["revision"] == hints.QWEN_REVISION
    assert "{" in writer.prompt({"sound_category": "bell"})
    writer.prompt({"sound_category": "bell"}, retry=True)
    assert "only the JSON object" in calls[-1][1][1]["content"]
    assert writer.generate(["one", "two"]) == ["{ generated ", "{ generated "]
    assert calls[-1][1]["do_sample"] is False
    assert calls[-1][1]["max_new_tokens"] == 120
    tokenizer.pad_token_id = 5
    writer.generate(["one"])
    assert calls[-1][1]["pad_token_id"] == 5

    calls.clear()
    custom = hints.Writer("org/custom-instruct", "cpu")
    assert custom.model_revision is None
    assert all("revision" not in event[2] for event in calls if event[0] in {"tokenizer_load", "model_load"})
    override = hints.Writer("org/custom-instruct", "cpu", revision="abc123")
    assert override.model_revision == "abc123"


class _CandidateFrame:
    def __init__(self, rows):
        self.rows = rows

    def itertuples(self):
        return iter(self.rows)


class _HintDataset:
    def __init__(self, candidates):
        self.candidates = candidates

    def split_candidates(self, split):
        assert split == "test"
        return _CandidateFrame(self.candidates)


def test_hint_main_generates_retries_reuses_metadata_and_falls_back(tmp_path, monkeypatch, capsys):
    candidates = [
        SimpleNamespace(category="Birds", group_key="qvim_dev:Birds/metal_bird.wav"),
        SimpleNamespace(category="Door", group_key="qvim_eval:Door/wood_bang.wav"),
    ]
    fake_data = types.ModuleType("vocalocate_demo.data")
    fake_data.load_dataset = lambda _cfg, benches: _HintDataset(
        [candidate for candidate in candidates if candidate.group_key.startswith(benches[0])]
    )
    monkeypatch.setitem(sys.modules, "vocalocate_demo.data", fake_data)
    moss_json = tmp_path / "moss.json"
    moss_json.write_text(json.dumps({"sounds": {
        candidates[0].group_key: {"status": "success", "tags": ["metallic", "clear"]},
        candidates[1].group_key: {"status": "fail", "tags": []},
    }}), encoding="utf-8")
    replies = iter([
        "not json", '{"combined_text_hint":"a clear bird ring"}',
        '{"combined_text_hint":"a wooden door bang"}',
    ])
    class FakeWriter:
        def __init__(self, *args, **kwargs):
            self.model_revision = kwargs.get("revision")

        def prompt(self, fields, retry=False):
            return f"{fields['sound_category']}:{retry}"

        def generate(self, prompts):
            return [next(replies) for _ in prompts]

    monkeypatch.setattr(hints, "Writer", FakeWriter)
    out = tmp_path / "generated"
    result = hints.main(["--lake", str(tmp_path), "--moss", str(moss_json), "--out", str(out), "--batch", "2"])
    saved = json.loads((out / "hints_moss.json").read_text())
    table = list(csv.DictReader((out / "hints.csv").open(encoding="utf-8")))
    key = candidates[0].group_key
    assert result["retried"] == 1 and result["fallbacks"] == 0
    assert saved[key]["_llm_reply"] == '{"combined_text_hint":"a wooden door bang"}'
    assert saved[key]["_llm_initial_reply"] == "not json"
    assert "acoustic" not in saved[candidates[1].group_key]
    assert result["no_acoustic_keywords"] == 1
    assert table[0]["class"] == "birds" and table[0]["class_filename"] == "birds metal bird"
    assert saved["_meta"]["llm_revision"] == hints.QWEN_REVISION
    assert saved["_meta"]["prompt_sha256"]
    assert "\"retried\": 1" in capsys.readouterr().out

    old = json.loads((out / "hints_moss.json").read_text())
    old["_meta"] = {"llm": "Qwen/Qwen2.5-3B-Instruct", "prompt": "old.txt"}
    (out / "cached.json").write_text(json.dumps(old), encoding="utf-8")
    replay_out = tmp_path / "replay"
    hints.main(["--lake", str(tmp_path), "--moss", str(moss_json), "--out", str(replay_out),
                "--combined-from", str(out / "hints_moss.json")])
    replay_meta = json.loads((replay_out / "hints_moss.json").read_text())["_meta"]
    assert replay_meta["llm_revision"] == hints.QWEN_REVISION

    with pytest.raises(ValueError, match="sounds object"):
        invalid = tmp_path / "invalid.json"
        invalid.write_text("{}", encoding="utf-8")
        hints.main(["--lake", str(tmp_path), "--moss", str(invalid), "--out", str(tmp_path / "bad")])
    with pytest.raises(ValueError, match="batch must be positive"):
        hints.main(["--lake", str(tmp_path), "--moss", str(moss_json), "--out", str(tmp_path / "bad"), "--batch", "0"])


def test_hint_main_replay_preserves_missing_provenance_and_fallback(tmp_path, monkeypatch):
    candidate = SimpleNamespace(category="Bell", group_key="qvim_dev:Bell/ring.wav")
    fake_data = types.ModuleType("vocalocate_demo.data")
    fake_data.load_dataset = lambda _cfg, benches: _HintDataset([candidate] if benches == ["qvim_dev"] else [])
    monkeypatch.setitem(sys.modules, "vocalocate_demo.data", fake_data)
    moss_file = tmp_path / "moss.json"
    moss_file.write_text(json.dumps({"sounds": {candidate.group_key: {"status": "fail", "tags": []}}}))
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"_meta": {"llm": "historical-model"}, candidate.group_key: {
        "_llm_reply": "bad reply", "literal_acoustic": "bell ring", "combined": "bell ring",
    }}))
    out = tmp_path / "fallback"
    result = hints.main(["--lake", str(tmp_path), "--moss", str(moss_file), "--out", str(out),
                         "--combined-from", str(old)])
    saved = json.loads((out / "hints_moss.json").read_text())
    assert result["fallbacks"] == 1 and result["no_acoustic_keywords"] == 1
    assert saved[candidate.group_key]["_fallback"] is True
    assert saved["_meta"]["llm_revision"] is None
    assert saved["_meta"]["llm_revision_status"] == "not recorded in source hints"
    assert saved["_meta"]["prompt_sha256"] is None
    assert saved["_meta"]["prompt_hash_status"] == "not recorded in source hints"


def test_hint_generation_fallback_and_cli_guard(tmp_path, monkeypatch):
    candidate = SimpleNamespace(category="Bell", group_key="qvim_dev:Bell/ring.wav")
    fake_data = types.ModuleType("vocalocate_demo.data")
    fake_data.load_dataset = lambda _cfg, benches: _HintDataset([candidate] if benches == ["qvim_dev"] else [])
    monkeypatch.setitem(sys.modules, "vocalocate_demo.data", fake_data)
    moss_file = tmp_path / "moss.json"
    moss_file.write_text(json.dumps({"sounds": {candidate.group_key: {"status": "success", "tags": ["bright"]}}}))
    responses = iter(["invalid", "still invalid"])

    class FakeWriter:
        def __init__(self, *_args, **_kwargs):
            self.model_revision = None

        def prompt(self, *_args, **_kwargs):
            return "prompt"

        def generate(self, _prompts):
            return [next(responses)]

    monkeypatch.setattr(hints, "Writer", FakeWriter)
    out = tmp_path / "fallback"
    result = hints.main(["--lake", str(tmp_path), "--moss", str(moss_file), "--out", str(out),
                         "--llm", "custom/model"])
    saved = json.loads((out / "hints_moss.json").read_text())
    assert result["fallbacks"] == 1 and result["retried"] == 1
    assert saved[candidate.group_key]["_fallback"] is True
    assert saved[candidate.group_key]["_llm_reply"] == "invalid"
    assert saved["_meta"]["llm_revision"] is None
    assert saved["_meta"]["llm_revision_status"] == "not pinned"

    missing_reply = tmp_path / "missing_reply.json"
    missing_reply.write_text(json.dumps({"_meta": {}, candidate.group_key: {}}))
    with pytest.raises(ValueError, match="missing cached replies"):
        hints.main(["--lake", str(tmp_path), "--moss", str(moss_file), "--out", str(tmp_path / "bad"),
                    "--combined-from", str(missing_reply)])
    with monkeypatch.context() as scoped:
        scoped.setattr(sys, "argv", [str(hints.__file__)])
        with pytest.raises(SystemExit):
            runpy.run_path(str(hints.__file__), run_name="__main__")


def test_manifest_relative_paths_are_portable_and_checked(tmp_path):
    (tmp_path / "audio").mkdir()
    (tmp_path / "audio" / "clip.wav").touch()
    assert manifests.relative(r"audio\clip.wav", tmp_path) == "audio/clip.wav"
    assert manifests.relative(str(tmp_path / "audio" / "clip.wav"), tmp_path) == "audio/clip.wav"
    with pytest.raises(ValueError):
        manifests.relative(str(tmp_path.parent / "outside.wav"), tmp_path)
    with pytest.raises(FileNotFoundError):
        manifests.relative("missing.wav", tmp_path)


class _ManifestDataset:
    def __init__(self, pairs, candidates):
        self.pairs, self.candidates = pairs, candidates

    def split_pairs(self, split):
        assert split == "test"
        return _CandidateFrame(self.pairs)

    def split_candidates(self, split):
        assert split == "test"
        return _CandidateFrame(self.candidates)


def test_manifest_main_maps_splits_links_targets_and_skips_missing_hints(tmp_path, monkeypatch, capsys):
    audio_root = tmp_path / "audio"
    audio_root.mkdir()
    candidates, pairs, hints_rows, sounds = {}, {}, [], {}
    for bench, category in (("qvim_dev", "Birds"), ("qvim_eval", "Door")):
        group = f"{bench}:{category}/ref.wav"
        audio = audio_root / f"{bench}_ref.wav"
        imitation = audio_root / f"{bench}_query.wav"
        audio.touch()
        imitation.touch()
        clip_id = f"ref-{bench}"
        candidates[bench] = [SimpleNamespace(clip_id=clip_id, clean_path=str(audio), category=category, group_key=group)]
        pairs[bench] = [SimpleNamespace(imitation_clip_id=f"query-{bench}", imitation_path=str(imitation),
                                        reference_clip_id=clip_id)]
        if bench == "qvim_dev":
            pairs[bench].append(SimpleNamespace(imitation_clip_id="orphan", imitation_path=str(imitation),
                                                reference_clip_id="not-in-candidate-manifest"))
        hints_rows.append({"group_key": group, "class": category.lower(), "class_filename": f"{category.lower()} source",
                           "acoustic": "clear, sharp", "literal_acoustic": "clear source, sharp", "combined": "a clear source"})
        sounds[group] = {"status": "success" if bench == "qvim_dev" else "fail",
                         "tags": ["clear", "sharp"] if bench == "qvim_dev" else []}
    hints_rows[1]["acoustic"] = ""
    fake_data = types.ModuleType("vocalocate_demo.data")
    fake_data.load_dataset = lambda _cfg, benches: _ManifestDataset(pairs[benches[0]], candidates[benches[0]])
    monkeypatch.setitem(sys.modules, "vocalocate_demo.data", fake_data)
    hint_file = tmp_path / "hints.csv"
    with hint_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=hints.COLUMNS)
        writer.writeheader()
        writer.writerows(hints_rows)
    moss_file = tmp_path / "moss.json"
    moss_file.write_text(json.dumps({"sounds": sounds}), encoding="utf-8")
    out = tmp_path / "manifests"
    result = manifests.main(["--lake", str(tmp_path), "--audio-root", str(audio_root), "--hints", str(hint_file),
                             "--moss", str(moss_file), "--out", str(out)])
    queries = list(csv.DictReader((out / "queries.csv").open(encoding="utf-8")))
    refs = list(csv.DictReader((out / "references.csv").open(encoding="utf-8")))
    assert result["query_rows"] == 9 and result["references"] == 2 and result["imitations"] == 2
    assert result["skipped_missing_hint"]["acoustic"] == 1
    assert {row["split"] for row in queries} == {"val", "test"}
    assert len({row["target_id"] for row in queries if row["split"] == "val"}) == 1
    assert all("\\" not in row["imitation_path"] for row in queries)
    assert all(not row["acoustic_keywords"] for row in queries if row["split"] == "test")
    assert refs[0]["audio_path"].endswith("_ref.wav")
    assert json.loads(capsys.readouterr().out)["references"] == 2


def test_manifest_missing_target_hints_fails(tmp_path, monkeypatch):
    audio = tmp_path / "audio.wav"
    audio.touch()
    candidate = SimpleNamespace(clip_id="ref", clean_path=str(audio), category="Bird", group_key="missing")
    pair = SimpleNamespace(imitation_clip_id="q", imitation_path=str(audio), reference_clip_id="ref")
    fake_data = types.ModuleType("vocalocate_demo.data")
    fake_data.load_dataset = lambda _cfg, _benches: _ManifestDataset([pair], [candidate])
    monkeypatch.setitem(sys.modules, "vocalocate_demo.data", fake_data)
    hints_file = tmp_path / "hints.csv"
    hints_file.write_text(",".join(hints.COLUMNS) + "\n", encoding="utf-8")
    moss_file = tmp_path / "moss.json"
    moss_file.write_text('{"sounds":{}}')
    with pytest.raises(KeyError):
        manifests.main(["--lake", str(tmp_path), "--audio-root", str(tmp_path), "--hints", str(hints_file),
                        "--moss", str(moss_file), "--out", str(tmp_path / "out")])


def test_manifest_module_cli_guard(monkeypatch):
    with monkeypatch.context() as scoped:
        scoped.setattr(sys, "argv", [str(manifests.__file__)])
        with pytest.raises(SystemExit):
            runpy.run_path(str(manifests.__file__), run_name="__main__")


def _metric_values(offset=0.0):
    return {metric: 0.2 + offset for metric in summary.METRICS}


def _write_summary_matrix(root, mutate=None):
    for seed_index, seed in enumerate(summary.SEEDS):
        folder = root / "runs" / seed
        folder.mkdir(parents=True)
        for condition in summary.CONDITIONS:
            alpha = 0.3 + seed_index / 100
            compatibility = {"checkpoint_sha256": f"checkpoint-{seed}", "clap_local_assets_sha256": "clap-hash",
                             "compatibility_hash": "same", "path": "/machine/model"}
            validation = {
                "phase": "validation", "validation_split": "val", "n_queries_scored": 966,
                "n_candidates": 118, "selected_alpha": alpha, "selected_text_weight": 1 - alpha,
                "hint_condition": condition, "compatibility": dict(compatibility),
                "uncertainty": {"method": "paired recording-group bootstrap", "seed": 490 + seed_index, "resamples": 1000},
                "diagnostics": {"selected": {"mrr": 0.4}},
            }
            evaluation = {
                "phase": "evaluation", "evaluation_split": "test", "n_queries_scored": 1036,
                "n_candidates": 97, "selected_alpha": alpha, "selected_text_weight": 1 - alpha,
                "hint_condition": condition, "compatibility": dict(compatibility),
                "uncertainty": validation["uncertainty"], "selected": _metric_values(0.03),
                "baselines": {method: _metric_values(offset) for method, offset in
                              (("voice_only", 0.0), ("text_only", 0.01), ("equal_weight", 0.02))},
                "paired_group_bootstrap_95ci": {},
            }
            for difference, center in (("selected_minus_voice_only", 0.03),
                                       ("selected_minus_text_only", -0.01),
                                       ("selected_minus_equal_weight", 0.01)):
                evaluation["paired_group_bootstrap_95ci"][difference] = {
                    metric: {"mean_difference": center, "ci95_low": center / 2,
                             "ci95_high": center * 1.5, "recording_groups": 97}
                    for metric in ("mrr", "within_category_mrr", "category_precision@20")
                }
            if mutate:
                mutate(seed, condition, validation, evaluation)
            (folder / f"{condition}_validation.json").write_text(json.dumps(validation), encoding="utf-8")
            (folder / f"{condition}_evaluation.json").write_text(json.dumps(evaluation), encoding="utf-8")


def test_summary_requires_all_runs_adds_recall_at_five_and_preserves_raw(tmp_path, monkeypatch):
    _write_summary_matrix(tmp_path)
    raw = tmp_path / "runs" / summary.SEEDS[0] / "class_validation.json"
    original = raw.read_bytes()
    scrubbed = summary.scrub(raw, [("/machine", "<WORK>")])
    assert scrubbed["compatibility"]["path"] == "<WORK>/model"
    assert raw.read_bytes() == original
    result = summary.summarize(tmp_path, [])
    assert len(result["conditions"]) == 5
    assert result["conditions"]["class"]["eval"]["selected"]["recall@5"] == pytest.approx(0.23)
    md = summary.markdown(result)
    assert "R@5 voice / text / equal / calibrated" in md
    assert "0.200 / 0.210 / 0.220 / 0.230" in md
    assert "+0.030" in md and "-0.010" in md

    summary.main(["--dir", str(tmp_path), "--scrub", "/machine=<WORK>"])
    assert json.loads((tmp_path / "summary.json").read_text())["conditions"]["combined"]["eval"]["selected"]["recall@5"] == pytest.approx(0.23)
    assert raw.read_bytes() == original
    with pytest.raises(SystemExit):
        summary.main(["--dir", str(tmp_path), "--scrub", "bad"])
    with monkeypatch.context() as scoped:
        scoped.setattr(sys, "argv", [str(summary.__file__), "--dir", str(tmp_path / "empty")])
        with pytest.raises(ValueError, match="exactly benchmark seeds"):
            runpy.run_path(str(summary.__file__), run_name="__main__")


@pytest.mark.parametrize("mutation, message", [
    ("weight", "selected_alpha do not match"),
    ("text_weight", "selected_text_weight do not match"),
    ("missing_weight", "selected_alpha must be finite"),
    ("infinite_weight", "selected_alpha must be finite"),
    ("out_of_range", "must be between 0 and 1"),
    ("compatibility", "compatibility fingerprints do not match"),
    ("missing_checkpoint", "missing the checkpoint hash"),
    ("uncertainty", "uncertainty settings do not match"),
    ("wrong_split", "split test"),
    ("wrong_phase", "split test"),
    ("wrong_validation_phase", "validation report must be phase=validation"),
    ("wrong_counts", r"expected \(966, 118\)"),
    ("missing_metric", "missing selected metrics"),
    ("missing_diagnostics", "missing selected diagnostics"),
    ("wrong_condition", "requested hint condition"),
    ("wrong_uncertainty", "1000-resample seed"),
])
def test_summary_rejects_inconsistent_pair(tmp_path, mutation, message):
    def mutate(seed, condition, validation, evaluation):
        if seed != summary.SEEDS[0] or condition != "class":
            return
        if mutation == "weight":
            evaluation["selected_alpha"] += 0.1
        elif mutation == "text_weight":
            evaluation["selected_text_weight"] = 0.99
        elif mutation == "missing_weight":
            validation.pop("selected_alpha")
        elif mutation == "infinite_weight":
            validation["selected_alpha"] = float("inf")
        elif mutation == "out_of_range":
            validation["selected_alpha"] = 1.5
        elif mutation == "compatibility":
            evaluation["compatibility"] = dict(evaluation["compatibility"], compatibility_hash="other")
        elif mutation == "missing_checkpoint":
            validation["compatibility"] = dict(validation["compatibility"])
            evaluation["compatibility"] = dict(evaluation["compatibility"])
            validation["compatibility"].pop("checkpoint_sha256")
            evaluation["compatibility"].pop("checkpoint_sha256")
        elif mutation == "uncertainty":
            evaluation["uncertainty"] = dict(evaluation["uncertainty"], resamples=500)
        elif mutation == "wrong_split":
            evaluation["evaluation_split"] = "val"
        elif mutation == "wrong_phase":
            evaluation["phase"] = "validation"
        elif mutation == "wrong_validation_phase":
            validation["phase"] = "evaluation"
        elif mutation == "wrong_counts":
            validation["n_candidates"] = 99
        elif mutation == "missing_metric":
            evaluation["selected"].pop("recall@5")
        elif mutation == "missing_diagnostics":
            validation.pop("diagnostics")
        elif mutation == "wrong_condition":
            validation["hint_condition"] = "combined"
        elif mutation == "wrong_uncertainty":
            validation["uncertainty"]["seed"] = 1

    _write_summary_matrix(tmp_path, mutate)
    with pytest.raises(ValueError, match=message):
        summary.summarize(tmp_path, [])


def test_summary_rejects_missing_pairs_unexpected_seeds_and_cross_condition_checkpoint(tmp_path):
    _write_summary_matrix(tmp_path)
    (tmp_path / "runs" / summary.SEEDS[-1] / "combined_evaluation.json").unlink()
    with pytest.raises(ValueError, match="Missing required"):
        summary.summarize(tmp_path, [])

    import shutil
    shutil.rmtree(tmp_path / "runs")
    _write_summary_matrix(tmp_path)
    extra = tmp_path / "runs" / "seed-493"
    extra.mkdir()
    with pytest.raises(ValueError, match="exactly benchmark seeds"):
        summary.summarize(tmp_path, [])

    def mutate(seed, condition, validation, evaluation):
        if seed == summary.SEEDS[0] and condition == "combined":
            validation["compatibility"]["checkpoint_sha256"] = "different checkpoint"
            evaluation["compatibility"]["checkpoint_sha256"] = "different checkpoint"

    shutil.rmtree(tmp_path / "runs")
    _write_summary_matrix(tmp_path, mutate)
    with pytest.raises(ValueError, match="same checkpoint and CLAP assets"):
        summary.summarize(tmp_path, [])

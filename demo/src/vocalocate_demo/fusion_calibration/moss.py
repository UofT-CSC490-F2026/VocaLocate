#!/usr/bin/env python3
"""Generate acoustic keywords with MOSS-Audio-4B-Instruct.

Input audio folders are searched recursively. The bundled prompt asks MOSS to
describe audible acoustic characteristics and return up to five keywords.
Each recording is analyzed once and the explicit keyword field is parsed.
Pipeline code can import the inference functions directly, or run this module
as a terminal command with ``python -m vocalocate_demo.fusion_calibration.moss``.
"""
from __future__ import annotations

import argparse
import math
import os
import re
import sys
from pathlib import Path

# Identifies the MOSS model weights and configurations to pull from HF
MODEL_ID = "OpenMOSS-Team/MOSS-Audio-4B-Instruct"

# Match the audio formats accepted by the data processing pipeline.
EXTENSIONS = {".wav", ".flac", ".aiff", ".aif", ".ogg", ".mp3"}

DEFAULT_PROMPT_FILE = Path(__file__).resolve().parent / "prompts" / "acoustic_keyword_gen_instruction.txt"
MODEL_REVISION = "3d06de33e750be89cf13630274d90fcee81d128f"


def load_prompt(path: Path | str | None = None, *, text: str | None = None) -> str:
    """Read one complete prompt, including task and output instructions.

    Explicit relative paths resolve from the working directory. The bundled
    default resolves beside this script. Headings are sent to MOSS as text;
    no section splitting or extra output instructions are added.
    """
    if path is not None and text is not None:
        raise ValueError("Choose a prompt file or inline prompt, not both")
    if text is None:
        prompt_path = Path(path).expanduser() if path is not None else DEFAULT_PROMPT_FILE
        text = prompt_path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError("Prompt must not be empty")
    return text.strip()


def _keyword_field_text(response: str) -> str | None:
    """Read the keyword line, or only explicit bullet continuations if it is blank."""
    lines = response.splitlines()
    for index, line in enumerate(lines):
        match = re.match(
            r"^\s*(?:\*\*)?Acoustic\s+Keywords(?:\*\*)?\s*:\s*(.*?)(?:\s*\*\*)?\s*$",
            line,
            flags=re.IGNORECASE,
        )
        if not match:
            continue
        inline = match.group(1).strip().strip("*").strip()
        if inline:
            return inline
        bullets = []
        bullet_pattern = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.+?)\s*$")
        for continuation in lines[index + 1:]:
            if not continuation.strip():
                if bullets:
                    break
                continue
            bullet = bullet_pattern.match(continuation)
            if not bullet:
                break
            bullets.append(bullet.group(1))
        return "\n".join(bullets)
    return None


def parse_annotation(raw: str) -> dict:
    """Parse the explicit acoustic-keywords field from the decoded response."""
    response = raw.strip()
    keyword_text = _keyword_field_text(response)
    candidates = split_tags(keyword_text or "")
    retained = candidates[:5]
    rejected = [tag for tag in retained if len(tag.split()) > 6]
    tags = [tag for tag in retained if len(tag.split()) <= 6]
    result = {"tags": tags, "status": "success", "final_model_output": response}
    if len(candidates) > 5:
        result["warning"] = (
            "More than five descriptors returned; only the first five unique items were considered in model order."
        )
    if rejected:
        result["status"] = "fail"
        result["error"] = "One or more retained descriptors exceeded six words and were excluded."
    elif not tags:
        result["status"] = "fail"
        result["error"] = "No Acoustic keywords field with usable descriptors was returned."
    return result


def split_tags(text: str) -> list[str]:
    """Clean explicit comma, semicolon, or bullet lists without inventing tags."""
    tags = []
    for item in re.split(r"[,;\n]", text):
        item = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", item)
        item = item.strip(" \t\r\n.\"'`*[]").lower().replace("_", " ")
        if item and item not in {"unknown", "none", "n/a"} and item not in tags:
            tags.append(item)
    return tags


def collect_audio(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise ValueError(f"Not an input folder: {folder}")
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)


def select_device(torch, requested: str) -> str:
    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available(), "cpu": True}
    if requested == "auto":
        return next(name for name, usable in available.items() if usable)
    if not available[requested]:
        raise ValueError(f"Requested device is unavailable: {requested}")
    return requested

def huggingface_auth_kwargs() -> dict[str, str]:
    """Read credentials injected by a shell or pipeline's secret manager.

    Leave authentication unspecified when HF_TOKEN is absent so public/local
    models and an existing `hf auth login` session continue to work. Do not
    print this dictionary or add it to annotation/report metadata.
    """
    token = os.environ.get("HF_TOKEN", "").strip()
    return {"token": token} if token else {}


def load_runtime(model_id: str, requested_device: str, revision: str | None = None):
    """Import the installed MOSS package and download/reuse cached HF weights."""
    import torch
    try:
        from src.modeling_moss_audio import MossAudioModel
        from src.processing_moss_audio import MossAudioProcessor
    except ImportError as exc:
        raise ImportError(
            "MOSS-Audio or its runtime dependencies are unavailable. Activate your "
            "MOSS environment and install the pinned MOSS-Audio package; see the "
            "fusion calibration guide in demo/results/fusion_calibration_qvim/README.md. "
            f"Original import error: {exc}"
        ) from exc

    device = select_device(torch, requested_device)
    revision = revision or (MODEL_REVISION if model_id == MODEL_ID else None)
    # Pipeline authentication step: inject HF_TOKEN into the job environment.
    auth_kwargs = huggingface_auth_kwargs()
    print(f"Loading {model_id} on {device}. First use downloads the model.", flush=True)
    model_kwargs = {
        "trust_remote_code": True,
        "dtype": torch.float32 if device == "cpu" else "auto",
        "device_map": device,
        **auth_kwargs,
    }
    if revision:
        model_kwargs["revision"] = revision
    model = MossAudioModel.from_pretrained(
        model_id, **model_kwargs,
    ).eval()
    processor_kwargs = {"trust_remote_code": True, "enable_time_marker": True, **auth_kwargs}
    if revision:
        processor_kwargs["revision"] = revision
    processor = MossAudioProcessor.from_pretrained(model_id, **processor_kwargs)
    return model, processor, torch


def generate_response(prompt, model, processor, torch, audio=None, max_new_tokens=1024):
    """Use MOSS's native audio tensors, dtype and token mask."""
    kwargs = {"text": prompt, "return_tensors": "pt"}
    if audio is not None:
        kwargs["audios"] = [audio]
    inputs = processor(**kwargs).to(model.device)
    if inputs.get("audio_data") is not None:
        inputs["audio_data"] = inputs["audio_data"].to(model.dtype)
    inputs["audio_input_mask"] = inputs["input_ids"] == processor.audio_token_id
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
        )
    input_length = inputs["input_ids"].shape[1]
    return processor.decode(output[0, input_length:], skip_special_tokens=True).strip()


def annotate_audio(audio, prompt, model, processor, torch) -> dict:
    """Analyze the recording once and parse only its explicit keyword field."""
    audio_response = generate_response(prompt, model, processor, torch, audio=audio)
    return {"raw_model_output": audio_response, **parse_annotation(audio_response)}


def generate_annotation(path, prompt, max_seconds, model, processor, torch) -> dict:
    """Return one annotation dictionary without generating files or importing report code."""
    from src.audio_io import load_audio

    sample_rate = int(processor.config.mel_sr)
    audio = load_audio(str(path), sample_rate=sample_rate)
    full_seconds = len(audio) / sample_rate
    if max_seconds is not None:
        audio = audio[:max(1, int(max_seconds * sample_rate))]
    if len(audio) == 0:
        raise ValueError("Empty audio")
    result = annotate_audio(audio, prompt, model, processor, torch)
    result.update(duration_sec=round(full_seconds, 3),
                  analyzed_sec=round(len(audio) / sample_rate, 3), sample_rate=sample_rate)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="SFX folder (searched recursively)")
    prompts = parser.add_mutually_exclusive_group()
    prompts.add_argument("--prompt", help="Complete inline prompt, including output-format instructions")
    prompts.add_argument("--prompt-file", type=Path,
                         help=f"Complete UTF-8 prompt file; default: bundled prompts/{DEFAULT_PROMPT_FILE.name}")
    parser.add_argument("--model", default=MODEL_ID, help="Hugging Face ID or local model directory")
    parser.add_argument("--model-revision", default=None,
                        help="Optional immutable Hugging Face commit; the official MOSS model is pinned by default")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="Optionally analyze only the first N seconds; default: entire recording")
    parser.add_argument("--limit", type=int, default=0, help="Process first N files; 0 means all")
    args = parser.parse_args(argv)
    if (args.max_seconds is not None and (not math.isfinite(args.max_seconds) or args.max_seconds <= 0)) or args.limit < 0:
        parser.error("--max-seconds must be positive and finite; --limit must be nonnegative")
    try:
        folder = args.folder.expanduser().resolve()
        files = collect_audio(folder)
        if args.limit:
            files = files[:args.limit]
        if not files:
            raise ValueError("No supported audio files found")
        prompt = load_prompt(args.prompt_file, text=args.prompt)
        model_id = str(Path(args.model).expanduser()) if args.model.startswith("~") else args.model
        model, processor, torch = load_runtime(model_id, args.device, revision=args.model_revision)
        failures = 0
        for index, path in enumerate(files, 1):
            source_key = path.relative_to(folder).as_posix()
            try:
                record = generate_annotation(path, prompt, args.max_seconds, model, processor, torch)
            except Exception as exc:
                record = {"status": "fail", "tags": [], "error": f"{type(exc).__name__}: {exc}"}
            failures += record["status"] != "success"
            print(f"[{index}/{len(files)}] {source_key}: {record['status']} "
                  f"Acoustic keywords: {', '.join(record.get('tags', [])) or '—'}", flush=True)
            if record.get("error"):
                print(f"  {record['error']}", flush=True)
        print(f"Processed {len(files)} file(s); {failures} failed.")
        return 1 if failures else 0
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

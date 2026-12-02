"""Build the five text-hint rungs for every QVIM DEV/EVAL reference sound.

The hints feed vocalocate_demo.fusion_calibration.qvim_calibration_manifests, which turns them into fusion_calibration's
(#76) query manifest. One hint per reference sound; every imitation of that sound gets it.

  class            the QVIM class alone ("dog barks"); deterministic.
  class_filename   the class plus the readable words of the reference file name ("dog barks english
                   shepherd deep barking lively"), following #74's literal-keyword prompt but without an
                   LLM: library codes, counters and extensions are dropped.
  acoustic         the MOSS-Audio keywords alone ("sharp, metallic, short"), from #74's moss.py run over
                   all 217 sounds by demo/modal/moss_modal.py. Describes the
                   sound without naming its source.
  literal_acoustic the class + file-name phrase followed by the keywords, joined without an LLM.
  combined         one search-style sentence written from #74's combined-hint prompt
                   (packaged prompts/combined_text_hint_instruction.txt) by a local instruct model, greedy, with
                   the reply prefilled with "{" and one retry. A reply that still fails validation falls
                   back to the literal_acoustic text and is counted.

    python -m vocalocate_demo.fusion_calibration.build_qvim_hints --lake $LAKE --moss results/fusion_calibration_qvim/moss_acoustic.json \
        --out results/fusion_calibration_qvim [--llm Qwen/Qwen2.5-3B-Instruct | --combined-from hints_moss.json]

Writes hints.csv (every rung) and hints_moss.json (the MOSS-based rungs with the LLM's raw replies).
--combined-from reuses the sentences from an earlier hints_moss.json instead of loading the LLM.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import re
from pathlib import Path

PROMPT = Path(__file__).resolve().parent / "prompts" / "combined_text_hint_instruction.txt"
BENCHES = ("qvim_dev", "qvim_eval")
COLUMNS = ("benchmark", "group_key", "class", "class_filename", "literal_acoustic", "combined", "acoustic")
QWEN_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
QWEN_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
GENERATION_SETTINGS = {"max_new_tokens": 120, "do_sample": False, "padding_side": "left", "prefill": "{"}


def _package_versions(names: tuple[str, ...]) -> dict[str, str | None]:
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


# -- deterministic hints ----------------------------------------------------------------------------
def _words(text: str) -> list[str]:
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)          # CamelCase -> Camel Case
    text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", text)    # PAPRRip -> PAPR Rip
    out = []
    for tok in re.split(r"[^A-Za-z0-9']+", text):
        if not tok or any(ch.isdigit() for ch in tok):
            continue                                            # counters, ids, codes like fd20o
        if tok.isupper() and len(tok) <= 5:
            continue                                            # opaque all-caps codes: PSE, BR, PAPR
        if len(tok) < 2 or not re.search(r"[aeiouyAEIOUY]", tok):
            continue
        out.append(tok.lower())
    return out


def literal_fields(category: str, group_key: str) -> tuple[str, str]:
    """(sound category, file-name phrase) as #74's literal prompt defines them, without an LLM."""
    cls = " ".join(_words(category)) or category.lower()
    name = Path(group_key.split(":", 1)[-1]).name
    name = re.sub(r"(\.(wav|flac|aiff?|ogg|mp3))+$", "", name, flags=re.IGNORECASE)
    parts = name.split("_")
    titled = [p for p in parts if " " in p.strip()]   # library names: keep the readable title segment
    return cls, " ".join(dict.fromkeys(_words(" ".join(titled or parts))))


def literal_hints(category: str, group_key: str) -> dict[str, str]:
    cls, phrase = literal_fields(category, group_key)
    combined = phrase if (not phrase or cls in phrase) else " ".join(dict.fromkeys(f"{cls} {phrase}".split()))
    return {"class": cls, "class_filename": combined or cls}


# -- LLM-written combined hint ----------------------------------------------------------------------
def parse(reply: str) -> dict | None:
    m = re.search(r"\{.*\}", reply, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    hint = obj.get("combined_text_hint") if isinstance(obj, dict) else None
    if not isinstance(hint, str) or not hint.strip() or len(hint.split()) > 40:
        return None
    return {"literal_description": str(obj.get("literal_description", "")).strip(), "combined_text_hint": hint.strip()}


class Writer:
    def __init__(self, model: str, device: str, revision: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        model_revision = revision or (QWEN_REVISION if model == QWEN_MODEL_ID else None)
        tokenizer_kwargs = {"padding_side": "left"}
        if model_revision:
            tokenizer_kwargs["revision"] = model_revision
        self.tok = AutoTokenizer.from_pretrained(model, **tokenizer_kwargs)
        dtype = torch.float16 if device == "cuda" else torch.float32
        model_kwargs = {"dtype": dtype}
        if model_revision:
            model_kwargs["revision"] = model_revision
        self.model = AutoModelForCausalLM.from_pretrained(model, **model_kwargs).to(device).eval()
        self.device = device
        self.model_id = model
        self.model_revision = model_revision
        self.instructions = PROMPT.read_text(encoding="utf-8").strip()

    def prompt(self, fields: dict, retry: bool = False) -> str:
        user = "Input:\n" + json.dumps(fields, ensure_ascii=False) + "\n\nOutput:"
        if retry:
            user += "\nReply with only the JSON object described above."
        msgs = [{"role": "system", "content": self.instructions}, {"role": "user", "content": user}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "{"

    def generate(self, prompts: list[str]) -> list[str]:
        batch = self.tok(prompts, return_tensors="pt", padding=True).to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**batch, max_new_tokens=120, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        return ["{" + t for t in self.tok.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)]


# -- main -------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> dict:
    from vocalocate_pipeline.config import PipelineConfig
    from vocalocate_demo.data import load_dataset

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lake", required=True)
    ap.add_argument("--moss", required=True, help="moss_acoustic.json from moss_modal.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--llm", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--llm-revision", default=None,
                    help="Immutable Hugging Face commit; the official Qwen model is pinned by default")
    ap.add_argument("--combined-from", help="reuse the LLM sentences of an earlier hints_moss.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args(argv)
    if args.batch <= 0:
        raise ValueError("--batch must be positive")

    moss_data = json.loads(Path(args.moss).read_text(encoding="utf-8"))
    moss = moss_data.get("sounds")
    if not isinstance(moss, dict):
        raise ValueError("MOSS JSON must contain a sounds object keyed by group_key")
    cfg = PipelineConfig(lake_root=Path(args.lake))
    rows = []
    for bench in BENCHES:
        for c in load_dataset(cfg, [bench]).split_candidates("test").itertuples():
            cls, phrase = literal_fields(c.category, c.group_key)
            m = moss.get(c.group_key, {})
            rows.append({"benchmark": bench, "key": c.group_key, "literal": literal_hints(c.category, c.group_key),
                         "fields": {"sound_category": cls,
                                    "additional_literal_descriptors": " ".join(w for w in phrase.split() if w not in cls.split()),
                                    "acoustic_keywords": m.get("tags", []) if m.get("status") == "success" else []}})

    old = None
    if args.combined_from:
        old = json.loads(Path(args.combined_from).read_text(encoding="utf-8"))
        missing = [r["key"] for r in rows if not isinstance(old.get(r["key"]), dict)
                   or not isinstance(old[r["key"]].get("_llm_reply"), str)]
        if missing:
            raise ValueError(f"Combined hints JSON is missing cached replies for: {', '.join(missing[:5])}")
        writer, replies = None, [old[r["key"]]["_llm_reply"] for r in rows]
    else:
        llm_revision = args.llm_revision or (QWEN_REVISION if args.llm == QWEN_MODEL_ID else None)
        writer = Writer(args.llm, args.device, revision=llm_revision)
        replies = []
        for i in range(0, len(rows), args.batch):
            replies += writer.generate([writer.prompt(r["fields"]) for r in rows[i:i + args.batch]])

    moss_hints, table, fallbacks, retried = {}, [], 0, 0
    for r, reply in zip(rows, replies):
        f = r["fields"]
        literal = " ".join(dict.fromkeys(f"{f['sound_category']} {f['additional_literal_descriptors']}".split()))
        literal_acoustic = literal + (", " + ", ".join(f["acoustic_keywords"]) if f["acoustic_keywords"] else "")
        initial_reply = reply
        got = parse(reply)
        if got is None and writer is not None:
            retried += 1
            retry_reply = writer.generate([writer.prompt(f, retry=True)])[0]
            got = parse(retry_reply)
            if got is not None:
                reply = retry_reply
        fallbacks += got is None
        entry = {"literal_acoustic": literal_acoustic,
                 "combined": got["combined_text_hint"] if got else literal_acoustic,
                 "_fields": f, "_llm_reply": reply, "_fallback": got is None}
        if reply != initial_reply:
            entry["_llm_initial_reply"] = initial_reply
        if f["acoustic_keywords"]:
            entry["acoustic"] = ", ".join(f["acoustic_keywords"])
        moss_hints[r["key"]] = entry
        table.append({"benchmark": r["benchmark"], "group_key": r["key"], **r["literal"],
                      **{k: entry.get(k, "") for k in ("literal_acoustic", "combined", "acoustic")}})

    llm_meta = old.get("_meta", {}) if old is not None else {}
    llm = llm_meta.get("llm", args.llm) if old is not None else args.llm
    previous_prompt_hash = llm_meta.get("prompt_sha256")
    meta = {
        "llm": llm,
        "llm_revision": llm_meta.get("llm_revision") if old is not None else writer.model_revision,
        "llm_revision_status": (
            "not recorded in source hints" if old is not None and not llm_meta.get("llm_revision")
            else "pinned" if (old is not None or llm_meta.get("llm_revision") or llm == QWEN_MODEL_ID)
            else "not pinned"
        ),
        "future_generation_revision": QWEN_REVISION,
        "prompt": llm_meta.get("prompt", PROMPT.name) if old is not None else PROMPT.name,
        "prompt_sha256": previous_prompt_hash if old is not None else hashlib.sha256(PROMPT.read_bytes()).hexdigest(),
        "prompt_hash_status": "not recorded in source hints" if old is not None and not previous_prompt_hash else "recorded",
        "future_generation_prompt_sha256": hashlib.sha256(PROMPT.read_bytes()).hexdigest(),
        "runtime_versions": llm_meta.get("runtime_versions", {}) if old is not None else
                            _package_versions(("torch", "transformers")),
        "generation_settings": llm_meta.get("generation_settings", "reused historical replies") if old is not None
                              else GENERATION_SETTINGS,
        "n": len(moss_hints), "retried": retried, "fallbacks": fallbacks,
        "no_acoustic_keywords": sum("acoustic" not in e for e in moss_hints.values()),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "hints_moss.json").write_text(json.dumps({"_meta": meta, **moss_hints}, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    with open(out / "hints.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    print(json.dumps(meta))
    return meta


if __name__ == "__main__":
    main()

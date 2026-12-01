"""Turn MOSS acoustic keywords into the extra hint rungs for alpha_hints.py.

For every QVIM DEV/EVAL reference sound this writes three hints, keyed by group_key:

  acoustic        the MOSS keywords alone ("sharp, metallic, short"): describes the sound without
                  naming its source, the least oracle-like hint.
  literal_acoustic the class + file-name phrase followed by the keywords, joined without an LLM.
  combined        one search-style sentence written by a text LLM from Carmen's combined-hint prompt
                  (scripts/moss-acoustic-tag-generation/prompts/combined_text_hint_instruction.txt),
                  as agreed: MOSS only lists keywords, and the sentence comes from the same kind of
                  local instruct model as the query extractor (#71), greedy, with the reply prefilled
                  with "{" and one retry. A reply that still fails validation falls back to the
                  literal_acoustic text and is counted.

    python scripts/combine_hints.py --lake $LAKE --moss results/alpha_hints/moss_acoustic.json \
        --out results/alpha_hints/hints_moss.json [--llm Qwen/Qwen2.5-3B-Instruct]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

PROMPT = (Path(__file__).resolve().parents[2] / "scripts" / "moss-acoustic-tag-generation" / "prompts"
          / "combined_text_hint_instruction.txt")


def references(lake: Path) -> list[tuple[str, str]]:
    import duckdb

    con = duckdb.connect(str(lake / "warehouse" / "vocalocate.duckdb"), read_only=True)
    try:
        return con.execute("SELECT group_key, category FROM v_sfx_candidates WHERE source IN "
                           "('qvim_dev', 'qvim_eval') AND split = 'test' ORDER BY group_key").fetchall()
    finally:
        con.close()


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
    def __init__(self, model: str, device: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model, padding_side="left")
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=dtype).to(device).eval()
        self.device = device
        self.instructions = PROMPT.read_text(encoding="utf-8").strip()

    def prompt(self, fields: dict) -> str:
        msgs = [{"role": "system", "content": self.instructions},
                {"role": "user", "content": "Input:\n" + json.dumps(fields, ensure_ascii=False) + "\n\nOutput:"}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "{"

    def generate(self, prompts: list[str]) -> list[str]:
        batch = self.tok(prompts, return_tensors="pt", padding=True).to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**batch, max_new_tokens=120, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        return ["{" + t for t in self.tok.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)]


def main(argv: list[str] | None = None) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from alpha_hints import literal_fields

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lake", required=True)
    ap.add_argument("--moss", required=True, help="moss_acoustic.json from scripts/moss-acoustic-tag-generation/moss_modal.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--llm", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args(argv)

    moss = json.loads(Path(args.moss).read_text(encoding="utf-8"))["sounds"]
    rows = []
    for key, category in references(Path(args.lake)):
        cls, phrase = literal_fields(category, key)
        extra = " ".join(w for w in phrase.split() if w not in cls.split())
        tags = moss.get(key, {}).get("tags", []) if moss.get(key, {}).get("status") == "success" else []
        rows.append({"key": key, "fields": {"sound_category": cls, "additional_literal_descriptors": extra,
                                            "acoustic_keywords": tags}})

    writer = Writer(args.llm, args.device)
    replies = []
    for i in range(0, len(rows), args.batch):
        replies += writer.generate([writer.prompt(r["fields"]) for r in rows[i:i + args.batch]])
    out, fallbacks, retried = {}, 0, 0
    for r, reply in zip(rows, replies):
        f = r["fields"]
        literal = " ".join(dict.fromkeys(f"{f['sound_category']} {f['additional_literal_descriptors']}".split()))
        literal_acoustic = literal + (", " + ", ".join(f["acoustic_keywords"]) if f["acoustic_keywords"] else "")
        got = parse(reply)
        if got is None:
            retried += 1
            got = parse(writer.generate([writer.prompt(f, retry=True)])[0])
        if got is None:
            fallbacks += 1
        entry = {"literal_acoustic": literal_acoustic,
                 "combined": got["combined_text_hint"] if got else literal_acoustic,
                 "_fields": f, "_llm_reply": reply, "_fallback": got is None}
        if f["acoustic_keywords"]:
            entry["acoustic"] = ", ".join(f["acoustic_keywords"])
        out[r["key"]] = entry
    meta = {"llm": args.llm, "prompt": PROMPT.name, "n": len(out), "retried": retried, "fallbacks": fallbacks,
            "no_acoustic_keywords": sum("acoustic" not in e for e in out.values())}
    Path(args.out).write_text(json.dumps({"_meta": meta, **out}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()

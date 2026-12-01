"""Choose the voice/text fusion weight α with text hints paired to QVIM imitations.

The app fuses voice and text as s = α·z(voice) + (1 − α)·z(text) (fusion.py) and ships α = 0.5,
because no voice + text benchmark existed for the VimSketch-trained model. This script builds one:
every QVIM DEV/EVAL imitation is paired with a text hint describing its target sound, and α is
chosen on DEV (seed-mean MRR, the 11-point grid of fusion.ALPHAS, ties to more voice) and reported
once on EVAL, held out.

Hints come in rungs, cheapest and most realistic first:

  class           the QVIM class alone ("birds"); deterministic.
  class_filename  the class plus the readable words of the reference file name ("birds bird noise"),
                  following the rules of the literal-keyword prompt on feat/generate-acoustic-labels-
                  for-ref-sfx (#74), but deterministic: no LLM.
  <extra rungs>   any rungs in --hints JSON, e.g. MOSS acoustic keywords or an LLM-written sentence:
                  {"<group_key>": {"acoustic_tags": "...", "combined": "..."}}, keyed by the candidate's
                  group_key (e.g. "qvim_eval:Birds/Bird Noise - 3.wav").

All imitations of one sound share its hint, so confidence intervals resample whole target sounds
(clusters), not queries: EVAL has 98 independent hints, not 1,039. Every hint is written from the
target itself (an oracle-style description, as a user who knows what they want would type), so the
text-only row is an upper bound for real hints, not an estimate of them.

Usage (from demo/, with the lake and the recipe-<seed> folders of the round 4 runs):

    python scripts/alpha_hints.py --lake $LAKE --runs $RUNS/recipe-490 $RUNS/recipe-491 $RUNS/recipe-492 \
        --model shared --device cuda --out results/alpha_hints [--hints hints.json]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from vocalocate_pipeline.config import PipelineConfig

from vocalocate_demo import train as T
from vocalocate_demo.data import load_dataset
from vocalocate_demo.evaluate import target_ranks
from vocalocate_demo.fusion import ALPHAS, fuse
from vocalocate_demo.stats import paired_bootstrap

BENCHES = ("qvim_dev", "qvim_eval")


# -- hints ------------------------------------------------------------------------------------------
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
    titled = [p for p in parts if " " in p.strip()]
    words = _words(" ".join(titled or parts))
    return cls, " ".join(dict.fromkeys(words))


def literal_hints(category: str, group_key: str) -> dict[str, str]:
    """The two deterministic rungs for one reference sound."""
    cls = " ".join(_words(category)) or category.lower()
    name = Path(group_key.split(":", 1)[-1]).name
    name = re.sub(r"(\.(wav|flac|aiff?|ogg|mp3))+$", "", name, flags=re.IGNORECASE)
    parts = name.split("_")
    titled = [p for p in parts if " " in p.strip()]
    if titled:  # library-style names (ANMLDog_Dog Barking Terrier_PSE_GEN_7utoG): keep the readable title
        parts = titled
    seen, words = set(), []
    for w in _words(" ".join(parts)):
        if w not in seen:
            seen.add(w)
            words.append(w)
    phrase = " ".join(words)
    combined = phrase if (not phrase or cls in phrase) else " ".join(dict.fromkeys(f"{cls} {phrase}".split()))
    return {"class": cls, "class_filename": combined or cls}


# -- scores -----------------------------------------------------------------------------------------
def bench_data(cfg: PipelineConfig, bench: str):
    ds = load_dataset(cfg, [bench])
    pairs, cands = ds.split_pairs("test"), ds.split_candidates("test")
    index = {cid: i for i, cid in enumerate(cands.clip_id)}
    pairs = pairs[pairs.reference_clip_id.isin(index)].reset_index(drop=True)
    target = np.array([index[r] for r in pairs.reference_clip_id])
    return ds, pairs, cands, target


def voice_sims(ds, pairs, cands, run: Path, model: str, checkpoint: str, device: str) -> np.ndarray:
    path = run / (f"{model}.benchsel.pt" if checkpoint == "bench" else f"{model}.pt")
    net, tcfg, _ = T.load(path, device)
    q = T.embed(net, ds, list(pairs.imitation_clip_id), "imitation", tcfg)
    c = T.embed(net, ds, list(cands.clip_id), "sfx", tcfg)
    return q @ c.T


def rr(sims: np.ndarray, target: np.ndarray) -> np.ndarray:
    return 1.0 / target_ranks(sims, target)


def metrics(ranks: np.ndarray) -> dict[str, float]:
    return {"mrr": float(np.mean(1.0 / ranks)), "recall@1": float(np.mean(ranks <= 1)),
            "recall@10": float(np.mean(ranks <= 10))}


def pick_alpha(curve: dict[float, float], lo: float = 0.0) -> float:
    """Best α by DEV MRR among α ≥ lo; ties go to more voice weight (as fusion.tune_alpha)."""
    return max(((a, m) for a, m in curve.items() if a >= lo - 1e-9), key=lambda t: (round(t[1], 12), t[0]))[0]


# -- main -------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lake", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="recipe-<seed> folders")
    ap.add_argument("--model", default="shared")
    ap.add_argument("--checkpoint", default="val", choices=("val", "bench"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--hints", help="JSON of extra hint rungs keyed by candidate group_key")
    ap.add_argument("--out", default="results/alpha_hints")
    ap.add_argument("--resamples", type=int, default=10_000)
    args = ap.parse_args(argv)

    from vocalocate_demo.text import ClapScorer, cached_audio_embeddings

    cfg = PipelineConfig(lake_root=Path(args.lake))
    extra = json.loads(Path(args.hints).read_text(encoding="utf-8")) if args.hints else {}
    clap = ClapScorer(device=args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    data, hint_rows = {}, []
    for bench in BENCHES:
        ds, pairs, cands, target = bench_data(cfg, bench)
        voice = [voice_sims(ds, pairs, cands, Path(r), args.model, args.checkpoint, args.device) for r in args.runs]
        audio = cached_audio_embeddings(cfg, f"{bench}__clap", list(cands.clip_id), list(cands.clean_path), clap)
        hints = []
        for row in cands.itertuples():
            h = literal_hints(row.category, row.group_key)
            h.update({k: v for k, v in extra.get(row.group_key, {}).items()
                          if not k.startswith("_") and isinstance(v, str) and v.strip()})
            hints.append(h)
            hint_rows.append({"benchmark": bench, "group_key": row.group_key, **h})
        rungs = sorted({k for h in hints for k in h}, key=lambda k: (k not in ("class", "class_filename"), k))
        text = {}
        for rung in rungs:
            missing = [i for i, h in enumerate(hints) if rung not in h]
            if missing:
                print(f"{bench}: rung {rung!r} missing for {len(missing)} of {len(hints)} sounds; skipped")
                continue
            vecs = clap.embed_text([h[rung] for h in hints])          # one hint per candidate sound
            text[rung] = (vecs @ audio.T)[target]                     # each query uses its target's hint
        data[bench] = {"voice": voice, "text": text, "target": target, "clusters": np.asarray(pairs.reference_clip_id)}

    pd.DataFrame(hint_rows).to_csv(out_dir / "hints.csv", index=False, lineterminator="\n")
    rungs = [r for r in data["qvim_dev"]["text"] if r in data["qvim_eval"]["text"]]

    def seed_ranks(bench: str, rung: str, alpha: float) -> np.ndarray:
        d = data[bench]
        return np.stack([target_ranks(fuse(v, d["text"][rung], alpha) if alpha < 1 else v, d["target"])
                         for v in d["voice"]])

    curve_rows, results = [], {"model": args.model, "checkpoint": args.checkpoint,
                               "seeds": [Path(r).name for r in args.runs], "rungs": {}}
    for rung in rungs:
        curves = {b: {a: float(np.mean([np.mean(1 / r) for r in seed_ranks(b, rung, a)])) for a in ALPHAS}
                  for b in BENCHES}
        for a in ALPHAS:
            curve_rows.append({"rung": rung, "alpha": a, "dev_mrr": curves["qvim_dev"][a],
                               "eval_mrr": curves["qvim_eval"][a]})
        chosen = {"free": pick_alpha(curves["qvim_dev"]), "voice_led": pick_alpha(curves["qvim_dev"], lo=0.5)}
        res = {"alpha": chosen, "benchmarks": {}}
        for bench in BENCHES:
            d = data[bench]
            voice_r = seed_ranks(bench, rung, 1.0)
            rows = {"voice_only": voice_r, "text_only": seed_ranks(bench, rung, 0.0)}
            for name, a in chosen.items():
                rows[f"fused_{name}"] = seed_ranks(bench, rung, a)
            table = {}
            for name, r in rows.items():
                m = [metrics(s) for s in r]
                table[name] = {k: float(np.mean([x[k] for x in m])) for k in m[0]}
                table[name]["seed_std_mrr"] = float(np.std([x["mrr"] for x in m]))
                if name != "voice_only":   # paired vs voice only, seed-averaged reciprocal rank per query
                    diff = (1 / r).mean(axis=0) - (1 / voice_r).mean(axis=0)
                    table[name]["vs_voice"] = paired_bootstrap(diff, clusters=d["clusters"],
                                                               n_resamples=args.resamples)
                if name.startswith("fused"):  # does the voice still add anything over the hint alone?
                    diff = (1 / r).mean(axis=0) - (1 / rows["text_only"]).mean(axis=0)
                    table[name]["vs_text"] = paired_bootstrap(diff, clusters=d["clusters"],
                                                              n_resamples=args.resamples)
            res["benchmarks"][bench] = {"n_queries": int(len(d["target"])),
                                        "n_sounds": int(len(set(d["clusters"]))), "rows": table}
        results["rungs"][rung] = res

    pd.DataFrame(curve_rows).to_csv(out_dir / "alpha_curve.csv", index=False, lineterminator="\n")
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "results.md").write_text(markdown(results, curve_rows), encoding="utf-8")
    print((out_dir / "results.md").read_text(encoding="utf-8"))
    return results


def markdown(results: dict, curve_rows: list[dict]) -> str:
    def ci(x: dict, key: str = "vs_voice") -> str:
        v = x.get(key)
        if not v:
            return "—"
        star = "**" if v["ci_lo"] > 0 or v["ci_hi"] < 0 else ""
        return f"{star}{v['delta']:+.3f} [{v['ci_lo']:+.3f}, {v['ci_hi']:+.3f}]{star}"

    lines = [f"# Voice + text fusion weight (α) on QVIM, model `{results['model']}` "
             f"({results['checkpoint']}-selected, seeds {', '.join(results['seeds'])})", "",
             "α chosen on QVIM DEV by seed-mean MRR (ties to more voice); EVAL is held out. "
             "Δ is paired against voice only, 95% CI resampling whole target sounds. "
             "Hints describe the target itself, so text rows are upper bounds for real user hints.", ""]
    for rung, res in results["rungs"].items():
        a = res["alpha"]
        lines += [f"## Hint rung `{rung}`: α = {a['free']} (free), {a['voice_led']} (α ≥ 0.5)", "",
                  "| Row | DEV MRR | DEV Δ vs voice | EVAL MRR | EVAL R@1 | EVAL R@10 | EVAL Δ vs voice "
                  "| EVAL Δ vs text only |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        dev, ev = res["benchmarks"]["qvim_dev"]["rows"], res["benchmarks"]["qvim_eval"]["rows"]
        for name in dev:
            lines.append(f"| {name} | {dev[name]['mrr']:.3f} | {ci(dev[name])} | {ev[name]['mrr']:.3f} | "
                         f"{ev[name]['recall@1']:.3f} | {ev[name]['recall@10']:.3f} | {ci(ev[name])} | "
                         f"{ci(ev[name], 'vs_text')} |")
        lines.append("")
    lines += ["## α curve (seed-mean MRR)", "", "| Rung | α | DEV | EVAL |", "| --- | ---: | ---: | ---: |"]
    lines += [f"| {r['rung']} | {r['alpha']} | {r['dev_mrr']:.3f} | {r['eval_mrr']:.3f} |" for r in curve_rows]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()

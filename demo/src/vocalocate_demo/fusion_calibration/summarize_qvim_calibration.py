"""Summarize the fusion_calibration (#76) QVIM runs across seeds.

Read results/fusion_calibration_qvim/runs/seed-*/<hint>_{validation,evaluation}.json,
validate the full 3-seed × 5-condition matrix, and write summary.json/results.md.
Optional path scrubbing is in memory; source run reports are never rewritten.

    python -m vocalocate_demo.fusion_calibration.summarize_qvim_calibration \\
        --dir results/fusion_calibration_qvim [--scrub /old/prefix=<WORK>]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

CONDITIONS = ("class", "class_filename", "acoustic", "literal_acoustic", "combined")
METHODS = ("voice_only", "text_only", "equal_weight", "selected")
METRICS = (
    "mrr", "recall@1", "recall@5", "recall@10", "category_precision@20",
    "top1_category_accuracy", "within_category_mrr",
)
DIFFS = ("selected_minus_voice_only", "selected_minus_text_only", "selected_minus_equal_weight")
SEEDS = ("seed-490", "seed-491", "seed-492")
VALIDATION_COUNTS = (966, 118)
EVALUATION_COUNTS = (1036, 97)


def scrub(path: Path, pairs: list[tuple[str, str]]) -> dict:
    """Read a report after replacing machine paths in memory."""
    text = path.read_text(encoding="utf-8")
    for old, new in pairs:
        for form in (json.dumps(old)[1:-1], old.replace("\\", "/")):
            text = text.replace(form, new)
    return json.loads(text)


def mean(xs: list[float]) -> float:
    return float(statistics.fmean(xs))


def _validate_pair(validation: dict, evaluation: dict, condition: str, seed: str) -> None:
    """Reject incomplete, wrong-split, or differently weighted report pairs."""
    label = f"{seed}/{condition}"
    if validation.get("phase") != "validation" or validation.get("validation_split") != "val":
        raise ValueError(f"{label} validation report must be phase=validation on split val")
    if evaluation.get("phase") != "evaluation" or evaluation.get("evaluation_split") != "test":
        raise ValueError(f"{label} evaluation report must be phase=evaluation on split test")
    for report, expected, split in (
        (validation, VALIDATION_COUNTS, "validation"),
        (evaluation, EVALUATION_COUNTS, "evaluation"),
    ):
        actual = (report.get("n_queries_scored"), report.get("n_candidates"))
        if actual != expected:
            raise ValueError(f"{label} {split} counts are {actual}, expected {expected}")
    for key in ("selected_alpha", "selected_text_weight"):
        validation_weight, evaluation_weight = validation.get(key), evaluation.get(key)
        if (not isinstance(validation_weight, (int, float)) or not math.isfinite(validation_weight)
                or not isinstance(evaluation_weight, (int, float)) or not math.isfinite(evaluation_weight)):
            raise ValueError(f"{label} validation and evaluation {key} must be finite numbers")
        if not 0 <= validation_weight <= 1 or not 0 <= evaluation_weight <= 1:
            raise ValueError(f"{label} validation and evaluation {key} must be between 0 and 1")
        if validation_weight != evaluation_weight:
            raise ValueError(f"{label} validation and evaluation {key} do not match")
    if not isinstance(validation.get("compatibility"), dict) or validation["compatibility"] != evaluation.get("compatibility"):
        raise ValueError(f"{label} validation and evaluation compatibility fingerprints do not match")
    if not validation["compatibility"].get("checkpoint_sha256"):
        raise ValueError(f"{label} compatibility fingerprint is missing the checkpoint hash")
    if validation.get("uncertainty") != evaluation.get("uncertainty"):
        raise ValueError(f"{label} validation and evaluation uncertainty settings do not match")
    uncertainty = validation.get("uncertainty", {})
    if (uncertainty.get("method") != "paired recording-group bootstrap"
            or uncertainty.get("resamples") != 1000
            or uncertainty.get("seed") != int(seed.removeprefix("seed-"))):
        raise ValueError(f"{label} uncertainty settings must use the recorded 1000-resample seed")
    if validation.get("hint_condition") != condition or evaluation.get("hint_condition") != condition:
        raise ValueError(f"{label} reports do not match the requested hint condition")
    for method in METHODS:
        metrics = evaluation.get("selected") if method == "selected" else evaluation.get("baselines", {}).get(method)
        if not isinstance(metrics, dict) or any(key not in metrics for key in METRICS):
            raise ValueError(f"{label} evaluation report is missing {method} metrics")
    diagnostics = validation.get("diagnostics", {}).get("selected")
    if not isinstance(diagnostics, dict) or "mrr" not in diagnostics:
        raise ValueError(f"{label} validation report is missing selected diagnostics")


def summarize(root: Path, pairs: list[tuple[str, str]]) -> dict:
    seeds = sorted(path.name for path in (root / "runs").glob("seed-*"))
    if tuple(seeds) != SEEDS:
        raise ValueError(f"Expected exactly benchmark seeds {SEEDS}; found {tuple(seeds)}")
    out = {"seeds": seeds, "conditions": {}}
    seed_fingerprints = {}
    for condition in CONDITIONS:
        validations, evaluations = [], []
        for seed in seeds:
            validation_path = root / "runs" / seed / f"{condition}_validation.json"
            evaluation_path = root / "runs" / seed / f"{condition}_evaluation.json"
            for report_path in (validation_path, evaluation_path):
                if not report_path.is_file():
                    raise ValueError(f"Missing required validation/evaluation report: {report_path}")
            validation = scrub(validation_path, pairs)
            evaluation = scrub(evaluation_path, pairs)
            _validate_pair(validation, evaluation, condition, seed)
            fingerprint = validation["compatibility"]
            previous = seed_fingerprints.setdefault(seed, fingerprint)
            if (previous.get("checkpoint_sha256") != fingerprint.get("checkpoint_sha256")
                    or previous.get("clap_local_assets_sha256") != fingerprint.get("clap_local_assets_sha256")):
                raise ValueError(f"{seed} {condition} does not use the same checkpoint and CLAP assets as its other conditions")
            validations.append(validation)
            evaluations.append(evaluation)

        methods = {
            method: {
                metric: mean([
                    (evaluation["selected"] if method == "selected" else evaluation["baselines"][method])[metric]
                    for evaluation in evaluations
                ])
                for metric in METRICS
            }
            for method in METHODS
        }
        differences = {}
        for difference in DIFFS:
            per_metric = {
                metric: [evaluation["paired_group_bootstrap_95ci"][difference][metric]
                         for evaluation in evaluations]
                for metric in ("mrr", "within_category_mrr", "category_precision@20")
            }
            differences[difference] = {
                metric: {
                    "mean_difference": mean([entry["mean_difference"] for entry in entries]),
                    "seeds_ci_above_0": sum(entry["ci95_low"] > 0 for entry in entries),
                    "seeds_ci_below_0": sum(entry["ci95_high"] < 0 for entry in entries),
                    "per_seed": entries,
                }
                for metric, entries in per_metric.items()
            }
        out["conditions"][condition] = {
            "alpha_per_seed": [report["selected_alpha"] for report in validations],
            "dev_mrr_selected": mean([report["diagnostics"]["selected"]["mrr"] for report in validations]),
            "eval_n_queries": evaluations[0]["n_queries_scored"],
            "eval_n_candidates": evaluations[0]["n_candidates"],
            "eval": methods,
            "eval_differences": differences,
        }
    return out


def markdown(summary: dict) -> str:
    n = len(summary["seeds"])
    fmt = lambda value: f"{value:.3f}"
    sig = lambda difference: (
        f"{difference['mean_difference']:+.3f} ({difference['seeds_ci_above_0']}/{n})"
        if difference["mean_difference"] >= 0
        else f"{difference['mean_difference']:+.3f} ({difference['seeds_ci_below_0']}/{n} below 0)"
    )
    first = next(iter(summary["conditions"].values()))
    lines = [
        "# fusion_calibration (#76) on QVIM: α chosen on DEV, reported on EVAL",
        "",
        f"Shared VimSketch model, seeds {', '.join(seed.removeprefix('seed-') for seed in summary['seeds'])}; "
        f"each seed is calibrated separately and the table averages them. EVAL: "
        f"{first['eval_n_queries']} imitations, {first['eval_n_candidates']} reference sounds. α grid step 0.01.",
        "",
        "## Exact-recording results on EVAL",
        "",
        "R@5 is recall@5. The four R@5 values are voice-only / text-only / equal-weight / calibrated.",
        "",
        "| Hint | α per seed (DEV) | Voice MRR | Text MRR | Equal MRR | Calibrated MRR | R@5 voice / text / equal / calibrated | Mean α | Calibrated − voice | Calibrated − text |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for condition, result in summary["conditions"].items():
        evaluation, differences = result["eval"], result["eval_differences"]
        r5 = " / ".join(fmt(evaluation[method]["recall@5"])
                        for method in ("voice_only", "text_only", "equal_weight", "selected"))
        alphas = ", ".join(f"{alpha:.2f}" for alpha in result["alpha_per_seed"])
        mean_alpha = statistics.fmean(result["alpha_per_seed"])
        lines.append(
            f"| `{condition}` | {alphas} | {fmt(evaluation['voice_only']['mrr'])} | "
            f"{fmt(evaluation['text_only']['mrr'])} | {fmt(evaluation['equal_weight']['mrr'])} | "
            f"**{fmt(evaluation['selected']['mrr'])}** | {r5} | {mean_alpha:.2f} | "
            f"{sig(differences['selected_minus_voice_only']['mrr'])} | "
            f"{sig(differences['selected_minus_text_only']['mrr'])} |"
        )
    lines += [
        "",
        "Differences are means over seeds from the paired bootstrap (resampling whole target sounds); "
        f"(k/{n}) counts seeds whose 95% interval is above 0.",
        "",
        "## What each branch contributes",
        "",
        "Category precision@20 is the share of the 20 shown results in the target's QVIM class. "
        "Within-category MRR is the rank of the exact recording among sounds in its class.",
        "",
        "| Hint | Category precision@20 voice / text / calibrated | Top-1 category voice / text / calibrated | Within-category MRR voice / text / calibrated | Within-category: calibrated − text |",
        "| --- | --- | --- | --- | ---: |",
    ]
    for condition, result in summary["conditions"].items():
        evaluation, differences = result["eval"], result["eval_differences"]
        trio = lambda metric: " / ".join(fmt(evaluation[method][metric])
                                         for method in ("voice_only", "text_only", "selected"))
        lines.append(
            f"| `{condition}` | {trio('category_precision@20')} | {trio('top1_category_accuracy')} | "
            f"{trio('within_category_mrr')} | "
            f"{sig(differences['selected_minus_text_only']['within_category_mrr'])} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", default="results/fusion_calibration_qvim")
    parser.add_argument("--scrub", nargs="*", default=[], help="PREFIX=TOKEN replacements applied in memory")
    args = parser.parse_args(argv)
    pairs = [tuple(item.split("=", 1)) for item in args.scrub]
    if any(len(pair) != 2 or not pair[0] for pair in pairs):
        parser.error("--scrub values must be nonempty PREFIX=TOKEN pairs")
    root = Path(args.dir)
    result = summarize(root, pairs)
    (root / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (root / "results.md").write_text(markdown(result), encoding="utf-8")
    print((root / "results.md").read_text(encoding="utf-8"))
    return result


if __name__ == "__main__":
    main()

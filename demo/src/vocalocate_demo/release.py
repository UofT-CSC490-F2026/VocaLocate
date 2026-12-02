"""Versioned model releases: one manifest binds the checkpoints, fusion.json and their provenance by hash.

A release is a folder of `<name>.pt` checkpoints plus an optional `fusion.json` (α per model). Its
`manifest.json` records each file's SHA-256, the checkpoint's `model_version` label, seed, preprocessing
and best validation MRR, the fusion weights and the CLAP model they were tuned with, and (when written at
training time) the code commit and data source. The release id is derived from the file hashes, so the
same files always get the same id and different files never share one.

Why hashes and not the `model_version` label: retraining with the same recipe and seed reuses the label,
so a label alone cannot tell the app that its cached embeddings or its α came from different weights.

`fusion.json` written by this code also lists the hash of each checkpoint its α was tuned on
(`"checkpoints"`). A fusion file copied next to different checkpoints is then rejected instead of being
applied silently. Older fusion files without that binding are still accepted.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)

MANIFEST = "manifest.json"
FUSION = "fusion.json"
SCHEMA = 1


class ReleaseError(ValueError):
    """A model folder that cannot be installed as a release (bad checkpoint, stale fusion.json, tampering)."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cache_key(model_version: str, digest: str) -> str:
    """The embedding-cache key for a checkpoint: its label plus a short content hash."""
    return f"{model_version}@{digest[:12]}"


def git_commit(cwd: Path | None = None) -> str | None:
    """The current commit, or None outside a git checkout (e.g. a Modal container)."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return (out.stdout.strip() or None) if out.returncode == 0 else None


def _checkpoint_info(path: Path, digest: str) -> dict:
    import torch

    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        version = ckpt["model_version"]
    except Exception as exc:
        reason = "no model_version" if isinstance(exc, KeyError) else f"{type(exc).__name__}: {exc}"
        raise ReleaseError(f"{path} is not a VocaLocate model checkpoint ({reason})") from exc
    hp, train = ckpt.get("hparams") or {}, ckpt.get("train") or {}
    vals = [h["val_mrr"] for h in ckpt.get("history") or [] if isinstance(h, dict) and "val_mrr" in h]
    return {
        "file": path.name,
        "sha256": digest,
        "bytes": path.stat().st_size,
        "model_version": version,
        "seed": train.get("seed"),
        "preprocessing": {k: hp.get(k) for k in ("encoder", "n_mels", "frames")},
        "val_mrr": round(float(max(vals)), 6) if vals else None,
    }


def read_fusion(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        alpha = {str(k): float(v) for k, v in data["alpha"].items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ReleaseError(f"{path} is not a fusion config ({type(exc).__name__}: {exc})") from exc
    bad = sorted(k for k, v in alpha.items() if not 0.0 <= v <= 1.0)
    if bad:
        raise ReleaseError(f"{path}: alpha must be between 0 and 1 (check {', '.join(bad)})")
    checkpoints = data.get("checkpoints")
    return {"clap": data.get("clap"), "alpha": alpha, "checkpoints": checkpoints if isinstance(checkpoints, dict) else None}


def write_fusion(folder: Path, clap: str | None, alpha: dict[str, float]) -> Path:
    """Write fusion.json bound to the hashes of the checkpoints in `folder` that its α was tuned on."""
    folder = Path(folder)
    bound = {n: sha256(folder / f"{n}.pt") for n in sorted(alpha) if (folder / f"{n}.pt").is_file()}
    out = folder / FUSION
    out.write_text(json.dumps({"clap": clap, "alpha": alpha, "checkpoints": bound}, indent=2), encoding="utf-8")
    return out


def describe(folder: Path, names, expected: dict | None = None) -> dict:
    """The manifest for the models in `folder` (nothing is written).

    `expected`, an earlier manifest of the same folder, is checked first, by hash alone, so a file that
    changed after the release was made is reported before anything is unpickled.
    """
    folder = Path(folder)
    files = {n: folder / f"{n}.pt" for n in names if (folder / f"{n}.pt").is_file()}
    digests = {n: sha256(p) for n, p in files.items()}
    fusion_path = folder / FUSION
    fusion_digest = sha256(fusion_path) if fusion_path.is_file() else None
    if expected is not None:
        want = {n: m["sha256"] for n, m in expected.get("models", {}).items()}
        for n in sorted(set(want) | set(digests)):
            if want.get(n) != digests.get(n):
                raise ReleaseError(f"{folder / (n + '.pt')} does not match {MANIFEST}: it changed after the "
                                   "release was made")
        if (expected.get("fusion") or {}).get("sha256") != fusion_digest:
            raise ReleaseError(f"{fusion_path} does not match {MANIFEST}: it changed after the release was made")

    models = {n: _checkpoint_info(p, digests[n]) for n, p in files.items()}
    fusion = None
    if fusion_digest is not None:
        f = read_fusion(fusion_path)
        for n, digest in (f["checkpoints"] or {}).items():
            if n in models and digest != models[n]["sha256"]:
                raise ReleaseError(f"{fusion_path} was tuned on a different {n}.pt; re-run the text test "
                                   "(recipe-text) for these checkpoints or remove fusion.json")
        fusion = {"file": FUSION, "sha256": fusion_digest, "clap": f["clap"],
                  "alpha": {n: a for n, a in f["alpha"].items() if n in models},
                  "bound": f["checkpoints"] is not None}
    ident = {n: m["sha256"] for n, m in models.items()}
    ident["fusion.json"] = fusion_digest
    rid = "r-" + hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:12]
    provenance = (expected or {}).get("provenance") or {}
    return {"schema": SCHEMA, "release": rid, "models": models, "fusion": fusion, "provenance": provenance}


def read_manifest(folder: Path) -> dict | None:
    path = Path(folder) / MANIFEST
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReleaseError(f"{path} is not a release manifest ({type(exc).__name__}: {exc})") from exc
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ReleaseError(f"{path} is not a release manifest this version understands (schema {SCHEMA})")
    return data


def verify(folder: Path, names) -> dict:
    """Check a folder against its manifest.json (if it has one) and return its manifest."""
    return describe(folder, names, read_manifest(folder))


def write_manifest(folder: Path, names, source: str | None = None, **provenance) -> dict | None:
    """Write manifest.json for a training run's output, stamped with where and when it was made.

    Folders without any app model (e.g. a recipe run of other negative sources) get no manifest.
    """
    folder = Path(folder)
    if not any((folder / f"{n}.pt").is_file() for n in names):
        return None
    man = describe(folder, names)
    man["provenance"] = {
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "code_commit": git_commit(Path(__file__).parent),
        "source": source,
        **provenance,
    }
    save_manifest(folder, man)
    return man


def stamp(folder: Path, names, **provenance) -> dict | None:
    """write_manifest for training code, after its results are saved: a folder it cannot describe (e.g. a
    fusion.json left by an earlier run, tuned on checkpoints this run replaced) is logged, not fatal."""
    try:
        return write_manifest(folder, names, **provenance)
    except ReleaseError as exc:
        log.warning("no manifest.json written for %s: %s (re-run recipe-text, or remove fusion.json)", folder, exc)
        return None


def refresh_manifest(folder: Path, names, **provenance) -> dict | None:
    """Re-describe a folder whose files changed on purpose (e.g. recipe-text added fusion.json).

    Keeps the provenance of an existing manifest (where the checkpoints were trained); without one it
    records only what the caller knows, never the current commit, which need not be the training commit.
    Folders without any app model get no manifest.
    """
    folder = Path(folder)
    if not any((folder / f"{n}.pt").is_file() for n in names):
        return None
    old = read_manifest(folder)
    man = describe(folder, names)
    man["provenance"] = (old or {}).get("provenance") or {k: v for k, v in provenance.items() if v is not None}
    save_manifest(folder, man)
    return man


def save_manifest(folder: Path, manifest: dict) -> None:
    tmp = Path(folder) / f".{MANIFEST}.tmp"
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(Path(folder) / MANIFEST)


def summary(manifest: dict) -> dict:
    """What the app shows about a release."""
    fusion = manifest.get("fusion") or {}
    return {
        "release": manifest["release"],
        "models": {n: {"model_version": m["model_version"], "sha256": m["sha256"][:12], "val_mrr": m["val_mrr"]}
                   for n, m in manifest["models"].items()},
        "fusion": {"clap": fusion.get("clap"), "alpha": fusion.get("alpha", {}), "bound": fusion.get("bound")}
        if fusion else None,
        "provenance": manifest.get("provenance") or {},
    }

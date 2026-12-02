#!/usr/bin/env bash
# Run fusion_calibration (#76) on QVIM: choose α on DEV ("val"), report once on EVAL ("test"),
# for every hint condition and every seed of the shared VimSketch model.
#   RUNS=.../models/vimsketch AUDIO_ROOT=... CLAP=.../clap-snapshot OUT=... WORK=... \
#     bash demo/scripts/run_qvim_calibration.sh
set -euo pipefail
: "${RUNS:?Set RUNS to the directory containing recipe-490, recipe-491 and recipe-492}"
: "${AUDIO_ROOT:?Set AUDIO_ROOT to the directory used to export the manifests}"
: "${CLAP:?Set CLAP to the local CLAP snapshot directory}"
: "${OUT:?Set OUT to the directory containing the newly exported benchmark inputs}"
: "${WORK:?Set WORK to the directory for preprocessing and score caches}"
PY="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda}"

# The phase reports record checkpoint and CLAP content hashes. Keep dependency and
# runtime details next to those reports for comparisons across machines.
"$PY" - "$OUT/calibration_runtime.json" "$DEVICE" <<'PYTHON'
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import torch

packages = ("torch", "transformers", "huggingface-hub", "numpy", "scipy", "soundfile", "pandas")
metadata = {
    "python": platform.python_version(),
    "platform": platform.platform(),
    "device": sys.argv[2],
    "cuda_runtime": torch.version.cuda,
    "seeds": [490, 491, 492],
    "dependency_versions": {package: version(package) for package in packages},
}
Path(sys.argv[1]).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
PYTHON

for seed in 490 491 492; do
  for cond in class class_filename acoustic literal_acoustic combined; do
    common=(--query-manifest "$OUT/queries.csv" --candidate-manifest "$OUT/references.csv"
            --audio-root "$AUDIO_ROOT" --checkpoint "$RUNS/recipe-$seed/shared.pt" --clap-model "$CLAP"
            --exclude-recordings "$OUT/cross_split_exclusions.csv" --hint-condition "$cond"
            --dataset qvim --device "$DEVICE" --output-dir "$WORK" --seed "$seed")
    mkdir -p "$OUT/runs/seed-$seed"
    val="$OUT/runs/seed-$seed/${cond}_validation.json"
    "$PY" -m vocalocate_demo.fusion_calibration.calibrate_fusion validate "${common[@]}" \
      --validation-split val --report "$val"
    alpha=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1], encoding='utf-8'))['selected_alpha'])" "$val")
    "$PY" -m vocalocate_demo.fusion_calibration.calibrate_fusion evaluate "${common[@]}" \
      --evaluation-split test --alpha "$alpha" --validation-report "$val" \
      --report "$OUT/runs/seed-$seed/${cond}_evaluation.json"
  done
done

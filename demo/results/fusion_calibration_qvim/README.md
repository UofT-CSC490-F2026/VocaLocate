# Fusion calibration (#76) on QVIM

This runs `fusion_calibration.calibrate_fusion` from #76 unchanged on real data for the first time.
QVIM DEV is the validation split (α chosen here, grid step 0.01). QVIM EVAL is the held-out split
(reported once at that α). The hints are the five rungs from `results/alpha_hints` (#75): `class`, `class_filename`,
MOSS `acoustic` keywords, `literal_acoustic`, and the LLM-written `combined` sentence. The shared
VimSketch model is calibrated separately for seeds 490, 491 and 492. **Start with [`results.md`](results.md).**

## Findings

- **It agrees with #75.** Two independent implementations give the same EVAL MRR (within 0.005)
  and the same α pattern: about 0.4–0.5 for hints that name the source, about 0.7 for MOSS keywords
  that only describe the sound. The shipped α = 0.5 is within 0.01 MRR of the selected α for every hint
  except `acoustic` (0.377 vs 0.391).
- **Text finds the kind of sound; the voice finds the exact recording.** With the class hint, text alone puts
  a sound of the right class first 96% of the time, against 49% for the voice. Within the right class,
  the voice ranks the exact recording better than text does (within-category MRR 0.602 vs 0.456).
  Fusion keeps both: 92% top-1 category, 0.567 within-category MRR, and the best overall MRR.
- **Fusion beats voice alone with every hint, in every seed**, including MOSS keywords that never name the
  source (+0.045).

## Files

| File | What it is |
| --- | --- |
| `queries.csv`, `references.csv` | #76's manifests for QVIM, from `scripts/qvim_calibration_manifests.py`. Audio paths are relative to the folder that holds the lake. |
| `hints.csv`, `moss_acoustic.json` | Inputs copied from #75's `results/alpha_hints`. The hints, and the MOSS keywords behind #74's annotation columns. |
| `cross_split_exclusions.csv` | `Whip/Whip06.wav` is the same recording in QVIM DEV and EVAL. Following #76's README, it is removed from both splits with `--exclude-recordings`, which drops 3 imitations per split. |
| `runs/seed-*/<hint>_{validation,evaluation}.json` | #76's own reports. Machine-specific paths are replaced by `<WORK>`, `<AUDIO_ROOT>` and `<CLAP …>`. |
| `summary.json`, `results.md` | Seed-averaged tables from `scripts/summarize_qvim_calibration.py`. |

## Caveats

- **These are the same oracle-style hints as #75.** They describe the target itself, and CLAP may have seen these
  Freesound-derived sounds, so the text and fused rows are upper bounds. The training-overlap audit
  (`--training-inventory`) was not run.
- **Category precision@20 is capped low on QVIM.** A class has about 5–6 reference sounds, so at most 5 or 6 of
  the 20 shown results can match (about 0.3). Compare the methods with each other, not with 1.0.
- **#76 cleans the audio again.** It runs the pipeline's cleaning and feature steps on the lake's already
  cleaned audio, so its voice scores can differ very slightly from #75's. EVAL voice-only MRR is 0.346 here,
  against 0.344 in #75.

## Reproduce

```bash
cd demo
python scripts/qvim_calibration_manifests.py --lake $LAKE --audio-root $AUDIO_ROOT \
    --hints results/fusion_calibration_qvim/hints.csv --moss results/fusion_calibration_qvim/moss_acoustic.json \
    --out results/fusion_calibration_qvim
RUNS=$RUNS AUDIO_ROOT=$AUDIO_ROOT CLAP=/path/to/clap-htsat-unfused-snapshot WORK=/tmp/calib \
    bash scripts/run_qvim_calibration.sh
python scripts/summarize_qvim_calibration.py --dir results/fusion_calibration_qvim \
    --compare results/alpha_hints/results.json
```

The 30 phases (5 hints × 3 seeds × validate/evaluate) took about an hour on an RTX 3070 Ti.

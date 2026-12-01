# Choosing the voice/text fusion weight α on QVIM

The app fuses a vocal imitation with an optional text hint as s = α·z(voice) + (1 − α)·z(CLAP text)
and ships α = 0.5. Until now there was no voice + text benchmark for the VimSketch-trained model, so
that α was a default. Here each QVIM DEV/EVAL imitation is paired with a text hint for its target
sound. α is chosen on DEV and reported once on EVAL. **Start with [`results.md`](results.md).**

## Hint rungs

| Rung | Example | Source |
| --- | --- | --- |
| `class` | `dog barks` | QVIM class name only; deterministic |
| `class_filename` | `dog barks english shepherd deep barking lively` | class plus the readable words of the reference file name; deterministic (codes, counters and extensions dropped) |
| extra rungs | MOSS acoustic keywords, an LLM-written sentence | `--hints hints.json`, keyed by `group_key` (#74's annotation workflow) |

`hints.csv` lists every hint used.

## Findings (shared model, 3 seeds, EVAL held out)

- **α = 0.5 is the DEV-optimal weight for class hints, and within 0.011 DEV MRR of the optimum
  (0.4) for file-name hints.** The shipped default stands; no change to `fusion.json`.
- **Fusion beats either signal alone.**
  - Class hint: EVAL MRR 0.344 (voice) → 0.509 (fused), +0.166 [+0.111, +0.222].
  - The voice adds +0.103 [+0.051, +0.156] over the class hint alone.
  - With a short hint the product is still query by imitation: the hint names the class, and the
    voice picks the sound within it.
- **A rich hint leaves the voice little to add.** With file-name hints, fused EVAL MRR is 0.569 vs
  0.532 for text alone; the interval for that +0.037 includes zero. The α curve does not collapse
  onto text (the optimum is 0.4–0.5), but the voice's extra contribution is not significant.

## Caveats

- **Hints describe the target itself** (an oracle-style user who knows what they want), so the
  text rows are upper bounds, not estimates for real hints. The file-name rung is closest to an
  oracle: library file names are often full descriptions.
- **CLAP may have seen these sounds.** LAION CLAP was trained on Freesound-derived data, and many
  QVIM references come from Freesound.
- **Intervals resample whole target sounds** (98 EVAL hints, not 1,039 queries), because all
  imitations of one sound share its hint.
- **DEV is used to choose α** here, unlike the voice-only results (where DEV was only reported).

## Reproduce

```bash
cd demo
python scripts/alpha_hints.py --lake $LAKE --runs $RUNS/recipe-490 $RUNS/recipe-491 $RUNS/recipe-492 \
    --model shared --device cuda --out results/alpha_hints
```

`$LAKE` and `$RUNS` are as in `results/qvim/README.md`. It runs in about 3 minutes on an RTX 3070
Ti, including CLAP audio embedding of the 217 reference sounds.

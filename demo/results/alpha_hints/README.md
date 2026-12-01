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
| `acoustic` | `high-pitched, sharp, brief, metallic, transient` | MOSS-Audio-4B-Instruct keywords only (Carmen's #74 prompt and parser), no source named |
| `literal_acoustic` | `sword shing hits, high-pitched, metallic, sharp, brief, resonant` | class + file-name phrase, then the MOSS keywords, joined without an LLM |
| `combined` | `A sword hits with a high-pitched, metallic, sharp, brief, and resonant sound.` | Carmen's combined-hint prompt, written by Qwen2.5-3B-Instruct (the extractor's model family, #71), greedy |

`hints.csv` lists every hint used. `moss_acoustic.json` holds MOSS's raw output per sound (model revision,
prompt hash, file hash); `hints_moss.json` holds the three MOSS-based hints and the LLM's raw replies.

**How the MOSS keywords were made.** `scripts/moss-acoustic-tag-generation/moss_modal.py` ran #74's `moss.annotate_audio` with its
acoustic prompt on all 217 QVIM DEV/EVAL reference clips (cleaned 32 kHz mono), on 4 Modal L4 GPUs in
a few minutes; 0 failures. The only change from #74: the WAV is decoded with soundfile and resampled
in the container, because MOSS's torchcodec loader could not find FFmpeg there. The prompt forbids source
names; 10 of 217 sounds still got one (mostly "hissing"/"rumble"; "thunder" on 4 clips).
`scripts/combine_hints.py` then wrote the two other MOSS rungs (all 217 LLM replies valid, no fallbacks).

## Findings (shared model, 3 seeds, EVAL MRR, EVAL held out)

| Hint | α (DEV) | Text only | Fused | Fused − voice (0.344) | Fused − text only |
| --- | ---: | ---: | ---: | ---: | ---: |
| `class` | 0.5 | 0.406 | 0.509 | +0.166 [+0.111, +0.222] | +0.103 [+0.051, +0.156] |
| `class_filename` | 0.4 | 0.532 | 0.569 | +0.226 [+0.164, +0.289] | +0.037 [−0.005, +0.080] |
| `acoustic` (MOSS) | 0.7 | 0.182 | 0.388 | +0.045 [+0.017, +0.074] | +0.206 [+0.135, +0.276] |
| `literal_acoustic` | 0.4 | 0.489 | 0.563 | +0.220 [+0.159, +0.282] | +0.074 [+0.027, +0.121] |
| `combined` (LLM sentence) | 0.4 | 0.480 | 0.544 | +0.200 [+0.140, +0.262] | +0.063 [+0.012, +0.115] |

- **α = 0.5 is a safe default.** DEV picks 0.4–0.5 for every hint that names the source, and 0.7
  (more voice) for keywords that only describe the sound. The shipped value stands; no change to
  `fusion.json`.
- **Fusion beats voice alone with every hint**, even MOSS keywords that never name the source
  (+0.045), the most realistic "describe how it sounds" hint here.
- **The voice keeps mattering.** It adds significantly over the hint alone for every hint except the
  file-name one, the closest to an oracle. The α curve never collapses onto text.
- **MOSS keywords make the text weaker on its own, not stronger.** Adding them to the literal phrase
  lowers text-only MRR from 0.532 to 0.489 (CLAP matches source names better than acoustic adjectives).
  Fused with voice, the gap almost closes (0.563 vs 0.569).
- **The LLM sentence does not beat plainly joined words** (0.544 vs 0.563 fused, 0.480 vs 0.489 text
  only; no paired CI computed). This matches the text-search finding in #71: the LLM's wording adds
  nothing CLAP can use.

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

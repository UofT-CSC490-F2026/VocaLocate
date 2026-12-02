# QVIM voice and text fusion

The experiment measures how text hints complement a vocal imitation when retrieving its exact sound effect. It uses the shared VimSketch voice encoder for seeds 490, 491, and 492, and CLAP HTSAT Unfused for text-to-audio scoring. The experiment workflow comes from [PR #74][74], [PR #76][76], and [PR #82][82].

## Data and hints

QVIM DEV selects the voice weight. QVIM EVAL measures performance at that fixed weight. The [exclusion list](cross_split_exclusions.csv) removes `Whip/Whip06.wav` and the imitations that target it from both splits. DEV then has 966 imitations and 118 reference recordings. EVAL has 1,036 imitations and 97 references.

| Condition | How it is made |
| --- | --- |
| `class` | Readable sound category from QVIM metadata |
| `class_filename` | Category and descriptive words from the reference filename after stripping library codes and counters |
| `acoustic` | MOSS acoustic keywords such as pitch, texture, and duration |
| `literal_acoustic` | The literal category and filename terms joined with the acoustic keywords |
| `combined` | A natural-language hint Qwen writes from the literal and acoustic fields |

Each reference gets one hint per condition and all its imitations reuse that hint. The [literal prompt](../../src/vocalocate_demo/fusion_calibration/prompts/literal_keyword_extraction_instruction.txt) defines the fields for deterministic extraction. The [acoustic prompt](../../src/vocalocate_demo/fusion_calibration/prompts/acoustic_keyword_gen_instruction.txt) drives MOSS. The [combined prompt](../../src/vocalocate_demo/fusion_calibration/prompts/combined_text_hint_instruction.txt) drives Qwen with greedy decoding and one retry on invalid JSON. A failed retry falls back to the joined descriptors.

Historically, MOSS-Audio-4B-Instruct annotated 217 cleaned reference clips on four Modal L4 GPUs with zero failures. The Modal runner decodes with SoundFile and resamples for MOSS. Qwen2.5-3B-Instruct returned 217 valid replies. The committed hints and raw reports preserve those outputs.

## Calibration and evaluation

For every query, z-score the frozen voice and CLAP scores separately across the same candidate recordings. Rank by `α × voice + (1 − α) × text`. DEV selects the α that maximizes MRR for each seed and hint condition, sweeping 0–1 in steps of 0.01 and preferring the higher α on a tie. EVAL compares that fixed α with voice-only (1), text-only (0), and equal weighting (0.5). Tied candidate scores are ordered by clip ID.

## Reproduce the results

Run the following Bash commands from the repository root.

### Regenerate the tables from committed reports

Requires Python 3.11 or later. The summarizer uses the standard library. It checks all 15 DEV/EVAL pairs and writes Markdown and JSON. This example uses a temporary directory.

```bash
HIST="$PWD/demo/results/fusion_calibration_qvim"
TABLES="$(mktemp -d)"
cp -R "$HIST/runs" "$TABLES/"
PYTHONPATH="$PWD/demo/src" python -m vocalocate_demo.fusion_calibration.summarize_qvim_calibration \
    --dir "$TABLES"
cmp "$HIST/results.md" "$TABLES/results.md"
cmp "$HIST/summary.json" "$TABLES/summary.json"
```

### Prepare audio and models for scoring

Install the packages in a Python 3.11+ virtual environment with an appropriate PyTorch build for your device.

```bash
python -m pip install -e ./pipeline -e './demo[text]' modal
```

Use the original cleaned QVIM lake, including the warehouse and silver audio, for a byte-level replay. To build a lake for a fresh run, extract `DEVDataset.zip` and `EVALDataset.zip` from [MR20VI][qvim] and ingest both sets into the same lake. A macOS rebuild reproduced the published hint and manifest entries, with machine-specific path prefixes, but reproduced the recorded WAV hashes for only 84 of 217 references.

```bash
LAKE=/absolute/path/to/lake
AUDIO_ROOT="$(dirname "$LAKE")"
vocalocate-pipeline --lake "$LAKE" ingest-dataset --source qvim_dev --path /path/to/DEVUpdatedDataset
vocalocate-pipeline --lake "$LAKE" ingest-dataset --source qvim_eval --path /path/to/EVALCheck2
```

Obtain the original `shared.pt` for each seed from the project’s training artifacts. The [VimSketch recipe](../../README.md#replicating-the-winners-data-and-protocol-vimsketch-qvim-dev-and-qvim-eval) writes them under `models/vimsketch/recipe-<seed>/`. With access to the original Modal volume, download them as shown below. Check their SHA-256 against the recorded values before scoring.

```bash
RUNS=/absolute/path/to/models/vimsketch
for seed in 490 491 492; do
    mkdir -p "$RUNS/recipe-$seed"
    modal volume get vocalocate-vim "/models/vimsketch/recipe-$seed/shared.pt" \
        "$RUNS/recipe-$seed/shared.pt"
done
shasum -a 256 "$RUNS"/recipe-{490,491,492}/shared.pt
```

| Seed | Checkpoint SHA-256 |
| --- | --- |
| 490 | `4ebb6485c71fedc7717e444d2b39f16a284d339898493e5ab3447913a35e770b` |
| 491 | `cd3b90820b3dc21c3cdd58fc3b328f763cb83281842a63b83abc10e5a517d7a9` |
| 492 | `5b29595b9fe136a29cd85b88b06797ed9c5a5a640b358c105f480e9ae278a3ce` |

Use the following CLAP model, tokenizer, and feature extractor files. The historical aggregate asset SHA-256 is `505a9d5c1914cb8e61d27b0dc47590d355ade367bc58aa52720ef53a476bb686`. The phase reports record the actual CLAP and checkpoint hashes used.

```bash
CLAP_CACHE="$(mktemp -d)"
CLAP="$(hf download laion/clap-htsat-unfused --revision 8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a \
    --cache-dir "$CLAP_CACHE" \
    config.json merges.txt preprocessor_config.json pytorch_model.bin \
    special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json)"
```

### Reuse the committed hints

This path skips MOSS and Qwen inference. With the QVIM lake, it regenerates the hints and manifests and prepares a separate directory for scores and reports.

```bash
HIST="$PWD/demo/results/fusion_calibration_qvim"
OUT="$(mktemp -d)"
WORK="$OUT/cache"
cp "$HIST/cross_split_exclusions.csv" "$OUT/"
cp "$HIST/moss_acoustic.json" "$OUT/"
python -m vocalocate_demo.fusion_calibration.build_qvim_hints \
    --lake "$LAKE" --moss "$OUT/moss_acoustic.json" --out "$OUT" \
    --combined-from "$HIST/hints_moss.json"
cmp "$HIST/hints.csv" "$OUT/hints.csv"
```

### Regenerate model hints

Start with a fresh output directory. Authenticate with Modal and run the MOSS GPU entry point. The image checks out MOSS-Audio at `66326e6e0db34f036c86a76ba005efa4830c69dd` and loads the model and processor at `3d06de33e750be89cf13630274d90fcee81d128f`. The historical annotation took minutes on four L4 GPUs.

```bash
HIST="$PWD/demo/results/fusion_calibration_qvim"
OUT="$(mktemp -d)"
WORK="$OUT/cache"
cp "$HIST/cross_split_exclusions.csv" "$OUT/"
modal run demo/modal/moss_modal.py --lake "$LAKE" --out "$OUT/moss_acoustic.json"
python -m vocalocate_demo.fusion_calibration.build_qvim_hints \
    --lake "$LAKE" --moss "$OUT/moss_acoustic.json" --out "$OUT" --device cuda
```

The Qwen tokenizer and model use the verified forward pin `aa8e72537993ba99e69dfaafa59ed015b17504d1`. The original runner's Qwen revision is absent from the committed metadata and could not be recovered from the available cache or logs. Reuse the committed hints to reproduce the original sentences.

For acoustic annotation of a local audio folder, install the same [MOSS-Audio source revision][moss] in your environment and run `python -m vocalocate_demo.fusion_calibration.moss --help`.

### Export and score

Run this after either hint path. The 30 validation and evaluation phases took about an hour on an RTX 3070 Ti. The wrapper defaults to CUDA and accepts `DEVICE=cpu` for a CPU run. New output includes the two manifests, seeded phase reports with input hashes, a runtime version record, and the regenerated tables. The annotations and hints record their own model revisions, prompt hashes, and generation settings where available.

```bash
python -m vocalocate_demo.fusion_calibration.qvim_calibration_manifests \
    --lake "$LAKE" --audio-root "$AUDIO_ROOT" --hints "$OUT/hints.csv" \
    --moss "$OUT/moss_acoustic.json" --out "$OUT"
RUNS="$RUNS" AUDIO_ROOT="$AUDIO_ROOT" CLAP="$CLAP" OUT="$OUT" WORK="$WORK" \
    bash demo/scripts/run_qvim_calibration.sh
python -m vocalocate_demo.fusion_calibration.summarize_qvim_calibration --dir "$OUT"
```

For other datasets, use `python -m vocalocate_demo.fusion_calibration.calibrate_fusion validate --help` and the equivalent `evaluate --help`. The query manifest links each imitation and text hint to an exact target ID and recording group. The reference manifest supplies those target IDs, their paths, categories, and split labels. Use relative audio paths, disjoint recording groups, the same models and exclusions for both phases, and the validation report and its selected α for evaluation. An optional `--training-inventory` audits overlap using recording IDs or audio hashes.

## Metrics and results

**MRR** averages the reciprocal rank of the exact target. **R@1/5/10** is the fraction of queries whose exact target appears within the first 1, 5, or 10 results. **Top-1 category accuracy** checks the first result's category. **Category precision@20** is the fraction of the first 20 results from the target's class. **Within-category MRR** averages reciprocal ranks within the target's class and requires at least two candidates there. The 95% paired intervals resample whole target recordings, with all their imitations and the same draw for both methods, 1,000 times per seed.

EVAL three-seed mean MRR and R@5 are shown in each metric cell.

| Hint | Text-only | Equal fusion | Mean DEV α | Calibrated fusion |
| --- | ---: | ---: | ---: | ---: |
| Category | 0.411 / 0.765 | 0.514 / 0.800 | 0.47 | 0.513 / 0.814 |
| Literal description | 0.536 / 0.861 | 0.564 / 0.831 | 0.42 | 0.572 / 0.860 |
| Acoustic | 0.184 / 0.283 | 0.377 / 0.601 | 0.68 | 0.391 / 0.612 |
| Literal + acoustic | 0.490 / 0.795 | 0.560 / 0.816 | 0.34 | 0.560 / 0.846 |
| Natural language | 0.481 / 0.806 | 0.541 / 0.830 | 0.41 | 0.546 / 0.863 |

Voice-only scored 0.346 MRR and 0.521 R@5. Calibrated fusion improved both metrics over voice-only in
every seed for all five hint conditions. For every condition, the paired 95% confidence interval for
the MRR improvement was above zero in all three seeds. [Generated table](results.md).

The category hint mostly identifies the class. Text top-1 category accuracy was 95.9%, versus 49.1%
for voice. Within that class, exact-recording MRR was higher for voice (0.602) than text (0.456). The
acoustic prompt asks for audible qualities and excludes source names. The original benchmark report
counted source names in 10 of the 217 MOSS hints. Calibrated fusion with acoustic hints improved MRR
by 0.045 over voice-only, with the paired interval above zero in all three seeds. [Original benchmark report][original].

Sound designers may provide a sentence or a short list of keywords/tags, so the benchmark evaluates both
forms. The natural-language `combined` condition averaged 0.546 MRR and 86.3% R@5. The concatenated
`literal_acoustic` condition averaged 0.560 MRR and 84.6% R@5. The R@5 comparison is descriptive and
has no significance test.

For the app's general-purpose default, retain α = 0.50 (equal weighting). Its mean EVAL MRR was within
0.01 of calibrated fusion in four of the five conditions. The mean DEV α across the four source-naming
conditions was 0.41, close to a fixed α = 0.40. A separate fixed-weight sensitivity analysis compared
α = 0.40 with α = 0.50 using 1,039 EVAL imitations and 98 references. The archived curve gives a mean
MRR change of +0.003 across the four source-naming conditions and −0.042 when fusion uses acoustic
hints. [Archived sensitivity curve][sensitivity].

Section 4.2 reports a 95% CI of [−0.008, +0.014] for the source-naming analysis and [−0.066, −0.017]
for the acoustic analysis. The source-naming gain is inconclusive, and the acoustic result shows a
significant decrease. The archived curve contains only aggregate scores, so replay verifies the point
estimates. The intervals are taken from Section 4.2.

See the [generated table](results.md) and [machine-readable summary](summary.json) for the reproducible current benchmark results.

## Limitations

- The hints use the target's own metadata and audio. CLAP may also have encountered QVIM's Freesound-derived
  audio during training. Treat the text and fused scores as optimistic upper bounds. Validation with
  real user sentences and keyword or tag hints is still needed. The historical reports mark the
  training-overlap audit as unperformed.
- The top-20 category precision is constrained by small candidate pools, with about five or six sounds per category.
- The fusion run cleans the lake audio a second time. This accounts for a small difference between the Section 4.1 voice-only result and this benchmark.

[74]: https://github.com/UofT-CSC490-F2026/VocaLocate/pull/74
[76]: https://github.com/UofT-CSC490-F2026/VocaLocate/pull/76
[82]: https://github.com/UofT-CSC490-F2026/VocaLocate/pull/82
[moss]: https://github.com/OpenMOSS/MOSS-Audio/tree/66326e6e0db34f036c86a76ba005efa4830c69dd
[original]: https://github.com/UofT-CSC490-F2026/VocaLocate/blob/fdae963c68bfa74dc42f96a0dbd6ad5faa871c22/demo/results/fusion_calibration_qvim/README.md
[qvim]: https://zenodo.org/records/17453307
[sensitivity]: https://github.com/UofT-CSC490-F2026/VocaLocate/blob/817ecc4e0e21edf6f0b42b68b35d2a700f4139e0/demo/results/alpha_hints/alpha_curve.csv

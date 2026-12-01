# Voice + text fusion weight (α) on QVIM, model `shared` (val-selected, seeds recipe-490, recipe-491, recipe-492)

α chosen on QVIM DEV by seed-mean MRR (ties to more voice); EVAL is held out. Δ is paired against voice only, 95% CI resampling whole target sounds. Hints describe the target itself, so text rows are upper bounds for real user hints.

## Hint rung `class`: α = 0.5 (free), 0.5 (α ≥ 0.5)

| Row | DEV MRR | DEV Δ vs voice | EVAL MRR | EVAL R@1 | EVAL R@10 | EVAL Δ vs voice | EVAL Δ vs text only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| voice_only | 0.289 | — | 0.344 | 0.201 | 0.651 | — | — |
| text_only | 0.364 | +0.074 [-0.004, +0.154] | 0.406 | 0.185 | 0.899 | +0.062 [-0.016, +0.146] | — |
| fused_free | 0.430 | **+0.141 [+0.097, +0.187]** | 0.509 | 0.310 | 0.891 | **+0.166 [+0.111, +0.222]** | **+0.103 [+0.051, +0.156]** |
| fused_voice_led | 0.430 | **+0.141 [+0.097, +0.187]** | 0.509 | 0.310 | 0.891 | **+0.166 [+0.111, +0.222]** | **+0.103 [+0.051, +0.156]** |

## Hint rung `class_filename`: α = 0.4 (free), 0.5 (α ≥ 0.5)

| Row | DEV MRR | DEV Δ vs voice | EVAL MRR | EVAL R@1 | EVAL R@10 | EVAL Δ vs voice | EVAL Δ vs text only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| voice_only | 0.289 | — | 0.344 | 0.201 | 0.651 | — | — |
| text_only | 0.423 | **+0.134 [+0.053, +0.214]** | 0.532 | 0.344 | 0.951 | **+0.189 [+0.101, +0.278]** | — |
| fused_free | 0.525 | **+0.236 [+0.182, +0.286]** | 0.569 | 0.371 | 0.940 | **+0.226 [+0.164, +0.289]** | +0.037 [-0.005, +0.080] |
| fused_voice_led | 0.514 | **+0.225 [+0.182, +0.268]** | 0.560 | 0.371 | 0.924 | **+0.217 [+0.164, +0.271]** | +0.028 [-0.022, +0.079] |

## α curve (seed-mean MRR)

| Rung | α | DEV | EVAL |
| --- | ---: | ---: | ---: |
| class | 0.0 | 0.364 | 0.406 |
| class | 0.1 | 0.383 | 0.421 |
| class | 0.2 | 0.399 | 0.450 |
| class | 0.3 | 0.415 | 0.475 |
| class | 0.4 | 0.427 | 0.500 |
| class | 0.5 | 0.430 | 0.509 |
| class | 0.6 | 0.414 | 0.492 |
| class | 0.7 | 0.387 | 0.465 |
| class | 0.8 | 0.353 | 0.425 |
| class | 0.9 | 0.322 | 0.382 |
| class | 1.0 | 0.289 | 0.344 |
| class_filename | 0.0 | 0.423 | 0.532 |
| class_filename | 0.1 | 0.456 | 0.541 |
| class_filename | 0.2 | 0.488 | 0.555 |
| class_filename | 0.3 | 0.517 | 0.573 |
| class_filename | 0.4 | 0.525 | 0.569 |
| class_filename | 0.5 | 0.514 | 0.560 |
| class_filename | 0.6 | 0.481 | 0.534 |
| class_filename | 0.7 | 0.439 | 0.497 |
| class_filename | 0.8 | 0.381 | 0.446 |
| class_filename | 0.9 | 0.332 | 0.393 |
| class_filename | 1.0 | 0.289 | 0.344 |

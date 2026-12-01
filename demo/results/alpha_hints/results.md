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

## Hint rung `acoustic`: α = 0.7 (free), 0.7 (α ≥ 0.5)

| Row | DEV MRR | DEV Δ vs voice | EVAL MRR | EVAL R@1 | EVAL R@10 | EVAL Δ vs voice | EVAL Δ vs text only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| voice_only | 0.289 | — | 0.344 | 0.201 | 0.651 | — | — |
| text_only | 0.141 | **-0.149 [-0.210, -0.089]** | 0.182 | 0.078 | 0.403 | **-0.161 [-0.245, -0.072]** | — |
| fused_free | 0.319 | **+0.030 [+0.006, +0.055]** | 0.388 | 0.228 | 0.751 | **+0.045 [+0.017, +0.074]** | **+0.206 [+0.135, +0.276]** |
| fused_voice_led | 0.319 | **+0.030 [+0.006, +0.055]** | 0.388 | 0.228 | 0.751 | **+0.045 [+0.017, +0.074]** | **+0.206 [+0.135, +0.276]** |

## Hint rung `combined`: α = 0.4 (free), 0.5 (α ≥ 0.5)

| Row | DEV MRR | DEV Δ vs voice | EVAL MRR | EVAL R@1 | EVAL R@10 | EVAL Δ vs voice | EVAL Δ vs text only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| voice_only | 0.289 | — | 0.344 | 0.201 | 0.651 | — | — |
| text_only | 0.452 | **+0.163 [+0.084, +0.241]** | 0.480 | 0.297 | 0.925 | **+0.137 [+0.048, +0.230]** | — |
| fused_free | 0.516 | **+0.226 [+0.177, +0.276]** | 0.544 | 0.334 | 0.939 | **+0.200 [+0.140, +0.262]** | **+0.063 [+0.012, +0.115]** |
| fused_voice_led | 0.509 | **+0.220 [+0.178, +0.262]** | 0.538 | 0.343 | 0.926 | **+0.195 [+0.145, +0.247]** | +0.058 [-0.002, +0.117] |

## Hint rung `literal_acoustic`: α = 0.4 (free), 0.5 (α ≥ 0.5)

| Row | DEV MRR | DEV Δ vs voice | EVAL MRR | EVAL R@1 | EVAL R@10 | EVAL Δ vs voice | EVAL Δ vs text only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| voice_only | 0.289 | — | 0.344 | 0.201 | 0.651 | — | — |
| text_only | 0.465 | **+0.175 [+0.092, +0.258]** | 0.489 | 0.280 | 0.879 | **+0.145 [+0.063, +0.231]** | — |
| fused_free | 0.509 | **+0.219 [+0.161, +0.277]** | 0.563 | 0.372 | 0.937 | **+0.220 [+0.159, +0.282]** | **+0.074 [+0.027, +0.121]** |
| fused_voice_led | 0.492 | **+0.203 [+0.156, +0.250]** | 0.558 | 0.376 | 0.918 | **+0.214 [+0.162, +0.266]** | **+0.069 [+0.014, +0.122]** |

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
| acoustic | 0.0 | 0.141 | 0.182 |
| acoustic | 0.1 | 0.158 | 0.205 |
| acoustic | 0.2 | 0.182 | 0.238 |
| acoustic | 0.3 | 0.217 | 0.280 |
| acoustic | 0.4 | 0.260 | 0.333 |
| acoustic | 0.5 | 0.300 | 0.376 |
| acoustic | 0.6 | 0.317 | 0.391 |
| acoustic | 0.7 | 0.319 | 0.388 |
| acoustic | 0.8 | 0.311 | 0.376 |
| acoustic | 0.9 | 0.300 | 0.359 |
| acoustic | 1.0 | 0.289 | 0.344 |
| combined | 0.0 | 0.452 | 0.480 |
| combined | 0.1 | 0.481 | 0.494 |
| combined | 0.2 | 0.497 | 0.518 |
| combined | 0.3 | 0.505 | 0.534 |
| combined | 0.4 | 0.516 | 0.544 |
| combined | 0.5 | 0.509 | 0.538 |
| combined | 0.6 | 0.477 | 0.522 |
| combined | 0.7 | 0.428 | 0.488 |
| combined | 0.8 | 0.376 | 0.438 |
| combined | 0.9 | 0.328 | 0.389 |
| combined | 1.0 | 0.289 | 0.344 |
| literal_acoustic | 0.0 | 0.465 | 0.489 |
| literal_acoustic | 0.1 | 0.489 | 0.504 |
| literal_acoustic | 0.2 | 0.497 | 0.524 |
| literal_acoustic | 0.3 | 0.509 | 0.551 |
| literal_acoustic | 0.4 | 0.509 | 0.563 |
| literal_acoustic | 0.5 | 0.492 | 0.558 |
| literal_acoustic | 0.6 | 0.458 | 0.534 |
| literal_acoustic | 0.7 | 0.417 | 0.494 |
| literal_acoustic | 0.8 | 0.369 | 0.441 |
| literal_acoustic | 0.9 | 0.326 | 0.389 |
| literal_acoustic | 1.0 | 0.289 | 0.344 |

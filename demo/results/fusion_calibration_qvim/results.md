# fusion_calibration (#76) on QVIM: α chosen on DEV, reported on EVAL

Shared VimSketch model, seeds 490, 491, 492; each seed is calibrated separately and the table averages them. EVAL: 1036 imitations, 97 reference sounds. α grid step 0.01.

## Exact-recording results on EVAL

R@5 is recall@5. The four R@5 values are voice-only / text-only / equal-weight / calibrated.

| Hint | α per seed (DEV) | Voice MRR | Text MRR | Equal MRR | Calibrated MRR | R@5 voice / text / equal / calibrated | Mean α | Calibrated − voice | Calibrated − text |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `class` | 0.48, 0.43, 0.51 | 0.346 | 0.411 | 0.514 | **0.513** | 0.521 / 0.765 / 0.800 / 0.814 | 0.47 | +0.167 (3/3) | +0.102 (3/3) |
| `class_filename` | 0.38, 0.42, 0.46 | 0.346 | 0.536 | 0.564 | **0.572** | 0.521 / 0.861 / 0.831 / 0.860 | 0.42 | +0.226 (3/3) | +0.036 (1/3) |
| `acoustic` | 0.65, 0.71, 0.68 | 0.346 | 0.184 | 0.377 | **0.391** | 0.521 / 0.283 / 0.601 / 0.612 | 0.68 | +0.045 (3/3) | +0.207 (3/3) |
| `literal_acoustic` | 0.32, 0.33, 0.36 | 0.346 | 0.490 | 0.560 | **0.560** | 0.521 / 0.795 / 0.816 / 0.846 | 0.34 | +0.214 (3/3) | +0.070 (3/3) |
| `combined` | 0.42, 0.41, 0.40 | 0.346 | 0.481 | 0.541 | **0.546** | 0.521 / 0.806 / 0.830 / 0.863 | 0.41 | +0.200 (3/3) | +0.065 (3/3) |

Differences are means over seeds from the paired bootstrap (resampling whole target sounds); (k/3) counts seeds whose 95% interval is above 0.

## What each branch contributes

Category precision@20 is the share of the 20 shown results in the target's QVIM class. Within-category MRR is the rank of the exact recording among sounds in its class.

| Hint | Category precision@20 voice / text / calibrated | Top-1 category voice / text / calibrated | Within-category MRR voice / text / calibrated | Within-category: calibrated − text |
| --- | --- | --- | --- | ---: |
| `class` | 0.169 / 0.232 / 0.231 | 0.491 / 0.959 / 0.917 | 0.602 / 0.456 / 0.567 | +0.111 (3/3) |
| `class_filename` | 0.169 / 0.233 / 0.233 | 0.491 / 0.919 / 0.948 | 0.602 / 0.575 / 0.612 | +0.037 (0/3) |
| `acoustic` | 0.169 / 0.121 / 0.184 | 0.491 / 0.274 / 0.570 | 0.602 / 0.538 / 0.610 | +0.072 (0/3) |
| `literal_acoustic` | 0.169 / 0.228 / 0.230 | 0.491 / 0.861 / 0.920 | 0.602 / 0.561 / 0.609 | +0.048 (2/3) |
| `combined` | 0.169 / 0.232 / 0.230 | 0.491 / 0.861 / 0.891 | 0.602 / 0.542 / 0.612 | +0.070 (3/3) |

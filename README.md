# VocaLocate

<!-- coverage-badge:start -->
[![Coverage](https://img.shields.io/badge/coverage-100%25%20lines%20%7C%20100%25%20branches-brightgreen)](#code-coverage)
<!-- coverage-badge:end -->

VocaLocate is a local-first desktop application for finding sound effects in your own library by vocal imitation, an imitation with a text hint, or text alone. This CSC490 repository also contains the data pipeline, research infrastructure and model experiments.

## Code coverage

<!-- coverage:start -->
| Python source | Lines | Line coverage | Branches | Branch coverage |
| --- | ---: | ---: | ---: | ---: |
| Pipeline | 1444/1444 | 100.00% | 382/382 | 100.00% |
| Demo | 6161/6161 | 100.00% | 1962/1962 | 100.00% |
| Modal training | 179/179 | 100.00% | 40/40 | 100.00% |
| **Combined** | 7784/7784 | **100.00%** | 2384/2384 | **100.00%** |
| Search UI (JavaScript) | 1675/1675 | 100.00% | 1172/1205 | 97.26% |

Scope: first-party VocaLocate Python code, plus the search UI's JavaScript on its own row (app.js, measured with c8 under jsdom; not part of the combined total or the gate). Terraform is checked separately by the infra workflow. Vendored EfficientAT and the A3/A4 Nanochat experiments are excluded.
<!-- coverage:end -->

The [coverage workflow](.github/workflows/coverage.yml) gates combined first-party Python line and branch coverage at 100%, including unexecuted files. JavaScript is measured separately (`cd demo && npm ci && npm run test:ui`), not included in that gate. Terraform has [separate checks](.github/workflows/infra.yml); vendored EfficientAT and the A3/A4 experiments are excluded. See the [pipeline tests](pipeline/README.md#tests) and [demo tests](demo/tests/) (`cd demo && python -m pytest -q`).

## Installation and usage

See the **[user installation instructions](USER_INSTALL_INSTRUCTIONS.md)** for prerequisites, [model files](USER_INSTALL_INSTRUCTIONS.md#pretrained-model-files), first-time setup, sample searches and troubleshooting.

| Method | macOS | Windows |
| --- | --- | --- |
| Manual (highly recommended) | Source setup documented | Source setup documented; verified on Windows 11 (Python 3.12) |
| Automated (pilot) | Local app launcher script | Wheel installer script with Start-menu shortcut (pilot; manual setup is the verified path) |

Get the selected model files from **[`VocaLocate-models-v1.zip`](https://github.com/UofT-CSC490-F2026/VocaLocate/releases/download/models-v1/VocaLocate-models-v1.zip)** on the [models-v1 release](https://github.com/UofT-CSC490-F2026/VocaLocate/releases/tag/models-v1). Extract the ZIP and import its `VocaLocate-models` folder; see the [model download and verification steps](USER_INSTALL_INSTRUCTIONS.md#pretrained-model-files). A standalone downloadable application binary has not been verified as published. The [sample search](USER_INSTALL_INSTRUCTIONS.md#first-search) uses the same audio folder as the A5 CLAP cache bug demonstration.

The following separate synthetic demonstration needs no final model weights or research datasets, though installing dependencies may require internet access:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ./pipeline -e ./demo
cd demo
vocalocate-demo -v run --small
vocalocate-demo app --workdir demo_out
```

Open the printed address (normally http://127.0.0.1:8765), select **Demo imitations**, and stop the foreground server with Ctrl+C. This trains small demonstration models, not the selected application model.

## System architecture

The local app cleans and indexes a user's SFX folders, caches embeddings, and encodes vocal queries with a shared MobileNetV3. CLAP embeds audio and text for text-hint retrieval; normalized voice and text scores can be fused. Text-only search uses a separate BM25/CLAP path with optional LLM-assisted query refinement. Audio processing and search run locally. Model downloads and optional external LLM text requests may use the network.

The [pipeline](pipeline/README.md) ingests datasets or libraries, cleans audio into 32 kHz mono, computes features and splits, and loads Parquet tables into DuckDB. AWS/Terraform runs the research pipeline; Modal provides GPU training, separate from local inference. See the [pipeline diagram](pipeline/docs/diagrams/architecture.png), [AWS deployment](infra/README.md#what-runs-where), and [app internals](demo/README.md#the-app).

## Non-functional requirements

| Requirement | Target | Evidence or qualification |
| --- | --- | --- |
| Privacy | User audio remains local | Local indexing and queries; downloads and optional external text requests are separate network uses. |
| Latency | Warm voice search p95 under 150 ms on a laptop CPU | A target; see [latency experiments](demo/README.md#latency). |
| Cost | AWS under $50/month; about $25 per training sweep | [Budget alerts](infra/bootstrap/main.tf); GPU training uses Modal. These are targets, not current bills. |
| Reproducibility | Repeatable experiments | Seeded splits, configuration fingerprints and recorded results; original data and checkpoints are needed for full reruns. |
| Model quality | Promotion above the quality bar | `vocalocate-promote` checks QVIM DEV MRR and regression thresholds; see [model selection](demo/README.md#choosing-the-apps-model). |
| Reliability / recovery | Rebuild production and restore data | Terraform and cross-region backup; see the [recovery drill](infra/disaster-recovery.md). |

## Model selection and reproducibility

The selected voice model is the shared MobileNetV3 trained on VimSketch, seed 492; the committed general-purpose fusion configuration uses α = 0.50. See [model selection](demo/README.md#choosing-the-apps-model), [voice evaluation](demo/results/qvim/README.md#commands), [fusion evaluation](demo/results/fusion_calibration_qvim/README.md#reproduce-the-results), [latency](demo/README.md#latency), and [promotion results](demo/results/promotion/). Replaying committed reports differs from rescoring or retraining, which requires original datasets and checkpoints and may require GPU access.

## Repository and technical documentation

| Component | Guide |
| --- | --- |
| Data ingestion, lake, warehouse and tests | [Pipeline](pipeline/README.md) |
| App, model training, experiments and tests | [Demo and ML](demo/README.md); [API contract](demo/APP_CONTRACT.md) |
| AWS deployment and recovery | [Infrastructure](infra/README.md); [recovery runbook](infra/disaster-recovery.md) |
| CI | [Coverage](.github/workflows/coverage.yml), [infrastructure](.github/workflows/infra.yml), [pipeline image](.github/workflows/pipeline-image.yml) |

A2 parts 1–3 cover schemas, datasets and the pipeline; parts 4–5 cover infrastructure and disaster recovery. The [A1 proposal](a1/a1.pdf) describes the original project.

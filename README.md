# SEDD domain adaptation: research report and presentation

This repository presents a small-scale study of domain adaptation for Score-Entropy Discrete Diffusion (SEDD), based on the ICML 2024 paper *Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution*. It contains the author's technical report and presentation, plus a concise account of the findings and limits.

> **Reproducibility status:** This is currently a **research-documentation release**, not a runnable reproduction. The available local project directory contains the paper authors' upstream code and empty placeholders for the author's training scripts, logs, sample outputs, and loss curve. Those placeholders are intentionally excluded. The report describes experiments, but the underlying checkpoints, datasets, and command history were not present in the supplied source directory. Results below should therefore be read as *reported*, not independently verified by this repository.

## Reported findings

- A 240-step domain supervised fine-tuning checkpoint was selected as the primary model after a unified retest. Its reported mean held-out loss was **58.2** (standard deviation **35.0**) under that retest protocol.
- The report also contains older loss figures, including a baseline near **987.5** and 240-step fine-tuning near **244.3**. These came from a different evaluation pipeline and must **not** be compared directly with the unified retest numbers.
- A DPO-style preference proxy distinguished reward-selected pairs, but conditional generation diagnostics were weaker than for the selected supervised model. It was an exploratory objective, not full RL or evidence of improved human readability.

See [experiment summary](docs/experiment-summary.md) for the method, figures, and interpretation. The original Chinese [technical report](docs/technical-report-zh.docx) and [presentation](docs/presentation-zh.pptx) provide the detailed source narrative.

## Repository map

- `docs/experiment-summary.md`: English overview and evidence caveats.
- `docs/technical-report-zh.docx`: original Chinese report.
- `docs/presentation-zh.pptx`: original Chinese presentation.

## Upstream and attribution

The model architecture and reference implementation belong to the [SEDD paper authors](https://github.com/louaaron/Score-Entropy-Discrete-Diffusion). Their repository is linked rather than copied here, so the distinction between upstream software and this project's research work is clear. The report and presentation are by Zephyr Huang. Contact the author for reuse permissions.

## Completing a runnable release

To make the experiments reproducible, the author's actual preprocessing and training scripts, dependency lockfile, dataset description or releasable sample, configuration files, random seeds, checkpoint provenance, and machine-readable evaluation outputs must be added. Until then, this repository makes no claim that a reader can regenerate the reported scores.

# SEDD domain adaptation and preference-guided experiments

Research code and selected evidence for a small-scale adaptation of Score-Entropy Discrete Diffusion (SEDD) to technical text. The work covers supervised fine-tuning, step and seed ablations, reward-guided selection, weak preference pairs, and an exploratory DPO-style proxy objective.

This repository was reconstructed from the author's July 2026 `SEDD_HR_Clean_Submission.zip`. It supersedes the initial documentation-only release. The source ZIP and the other local project folder were not modified.

## Main finding

The project selected `domain_sft_v2_240` as its stable checkpoint. The DPO-style proxy separated reward-selected chosen/rejected examples during training, but its generation diagnostic did not justify replacing the selected supervised model. The reward labels are heuristic rather than human preferences, and the proxy is not full reinforcement learning.

The [experiment summary](docs/experiment-summary.md) distinguishes historical evaluation numbers from a later unified retest. The [original project report](docs/project-report.md) and [selected metrics](results/metrics/) retain the detailed evidence.

## Repository contents

| Location | Contents |
| --- | --- |
| `src/` | 13 non-empty project scripts recovered from the submission ZIP |
| `results/metrics/` | 13 machine-readable metric and training-log files |
| `results/reports/` | 13 stage reports and previews |
| `results/samples/` | 3 selected generated-sample files |
| `docs/` | project report, notes, experiment summary, and original Chinese presentation/report |

The upstream SEDD implementation is [maintained by the paper authors](https://github.com/louaaron/Score-Entropy-Discrete-Diffusion) and is linked rather than copied. `run_sample.py` and `run_sample_cond.py` in the ZIP match upstream-style entry points and are excluded to keep authorship clear.

## Reproduction status

The recovered package supports **code review and evidence review**. It is not a one-command replay of every stage: model weights, the full raw dataset/output tree, and the Stage 11 and Stage 14 driver scripts are absent from the submission ZIP. Some scripts assume a Linux project root at `~/SEDD-TakeHome` and imports from the upstream SEDD checkout. See [reproduction guide](docs/reproduce.md) for the parts that can be rerun and the remaining requirements. No result is claimed as independently rerun in this repository.

## Attribution

Project scripts, reports, and selected evidence: Zephyr Huang. SEDD model architecture and upstream reference code: Lou, Meng, and Ermon, *Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution*, ICML 2024. Contact the respective authors for reuse permissions; this repository does not declare a new licence for upstream code or model weights.

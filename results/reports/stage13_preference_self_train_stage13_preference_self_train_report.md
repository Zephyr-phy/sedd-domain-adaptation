# Stage 13: Chosen-Only Preference Self-Training Report

Generated at: `2026-07-06T17:43:14`

## 1. Goal

This stage performs a lightweight preference self-training experiment. It uses the filtered chosen texts from Stage 12 as positive examples and fine-tunes two candidate base checkpoints separately.

## 2. Compared Starting Checkpoints

- `from_120`: `/home/asus/SEDD-TakeHome/outputs/domain_sft_v2/hf_model`
- `from_240`: `/home/asus/SEDD-TakeHome/outputs/domain_sft_v2_steps240/hf_model`

## 3. Training Setup

- chosen texts: `7`
- held-out evaluation texts: `10`
- train steps: `60`
- learning rate: `2e-06`
- sequence length: `128`
- batch size: `1`
- seed: `1313`

## 4. Loss Comparison

| model | preference loss before | preference loss after | heldout loss before | heldout loss after |
|---|---:|---:|---:|---:|
| `from_120` | 528.0801 | 760.4795 | 263.6030 | 273.0419 |
| `from_240` | 702.6270 | 650.2666 | 314.3256 | 240.0959 |

## 5. Interpretation

If preference loss decreases while held-out loss remains similar or improves, the preference self-training step is useful. If preference loss decreases but held-out loss becomes much worse, the model is probably overfitting the small chosen-only corpus.

## 6. Limitation

This is not full reinforcement learning. It only trains on chosen examples produced by a handcrafted reward function. The preference supervision should therefore be treated as weak supervision rather than human preference ground truth.

## 7. Recommended Next Step

Generate conditional samples from both Stage 13 checkpoints and compare them against Stage 9/10 reward diagnostics. Only proceed to stronger RL-lite or DPO-style training if Stage 13 does not damage held-out loss too much.

## 8. Rollback

This stage does not modify earlier checkpoints. To remove this stage, delete:

`/home/asus/SEDD-TakeHome/outputs/stage13_preference_self_train`

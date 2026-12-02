# Stage 14: Post-Preference Generation Evaluation Report

Generated at: `2026-07-06T18:07:25`

## 1. Goal

This stage evaluates whether the Stage 13 preference self-trained checkpoints actually improve generation quality.

Stage 13 showed that `preference_from_240` improved held-out loss. Stage 14 checks whether this improvement also appears in generated samples.

## 2. Compared Models

- `domain_sft_v2_240`
- `preference_from_120`
- `preference_from_240`

## 3. Evaluation Modes

Each model was tested with:

- unconditional generation
- conditional generation

The conditional prompt was:

- prefix: `Score entropy is`
- suffix: `for discrete diffusion models.`

## 4. Aggregate Diagnostics

| model | mode | n | mean_score | std_score | domain | target | off_topic | repetition | symbol |
|---|---|---|---|---|---|---|---|---|---|
| domain_sft_v2_240 | conditional | 5 | 257.882 | 115.553 | 37.40 | 3.80 | 0.60 | 0.4680 | 0.0377 |
| domain_sft_v2_240 | unconditional | 5 | -101.150 | 107.875 | 4.00 | 0.00 | 2.60 | 0.4152 | 0.0447 |
| preference_from_120 | conditional | 5 | 207.508 | 50.887 | 32.40 | 3.00 | 0.40 | 0.4695 | 0.0419 |
| preference_from_120 | unconditional | 5 | -124.397 | 96.233 | 2.80 | 0.00 | 3.20 | 0.4198 | 0.0463 |
| preference_from_240 | conditional | 5 | 217.907 | 57.929 | 33.00 | 3.20 | 0.40 | 0.4579 | 0.0399 |
| preference_from_240 | unconditional | 5 | -92.345 | 91.312 | 3.80 | 0.00 | 2.20 | 0.3992 | 0.0441 |

## 5. Top 10 Generated Samples by Diagnostic Score

| rank | model | mode | seed | score | domain | target | off_topic | repetition | symbol |
|---|---|---|---|---|---|---|---|---|---|
| 1 | domain_sft_v2_240 | conditional | 2 | 420.089 | 52 | 6 | 0 | 0.4305 | 0.0404 |
| 2 | domain_sft_v2_240 | conditional | 1 | 365.731 | 54 | 3 | 1 | 0.5059 | 0.0394 |
| 3 | preference_from_240 | conditional | 0 | 296.947 | 42 | 3 | 0 | 0.4669 | 0.0358 |
| 4 | preference_from_120 | conditional | 2 | 292.690 | 42 | 3 | 0 | 0.4412 | 0.0462 |
| 5 | preference_from_240 | conditional | 1 | 251.309 | 42 | 3 | 2 | 0.4712 | 0.0431 |
| 6 | domain_sft_v2_240 | conditional | 0 | 218.360 | 32 | 3 | 0 | 0.4510 | 0.0365 |
| 7 | preference_from_120 | conditional | 4 | 216.330 | 32 | 3 | 0 | 0.4580 | 0.0382 |
| 8 | preference_from_240 | conditional | 2 | 210.238 | 29 | 4 | 0 | 0.4103 | 0.0408 |
| 9 | preference_from_240 | conditional | 4 | 209.499 | 31 | 3 | 0 | 0.4461 | 0.0385 |
| 10 | preference_from_120 | conditional | 0 | 199.346 | 30 | 3 | 0 | 0.4544 | 0.0402 |

## 6. Current Best Conditional Model

Based on the automatic diagnostic score, the current best conditional model is:

`domain_sft_v2_240`

This should not be accepted blindly. It should be checked together with qualitative reading of the generated text.

## 7. Interpretation

If `preference_from_240` ranks above `domain_sft_v2_240`, then Stage 13 preference self-training improved generation quality, not just held-out loss.

If `preference_from_240` has lower score or worse text quality, then the safer rollback checkpoint is still `domain_sft_v2_240`.

The diagnostic score is only a proxy. It rewards domain words and target words, while penalizing off-topic terms, repetition, and noisy symbols.

## 8. Limitation

This is still not full reinforcement learning.

The preference signal comes from a handcrafted reward function and filtered generated candidates. Therefore, this stage should be described as weak preference self-training or RL-lite preparation.

## 9. Recommended Next Step

Read the top samples manually. Then choose one of two routes:

1. If `preference_from_240` is clearly better:
   - use it as the new base checkpoint
   - proceed to stronger preference optimization or DPO-style training

2. If `preference_from_240` is not clearly better:
   - roll back to `domain_sft_v2_240`
   - improve reward design before doing further preference training

## 10. File Locations

- Metrics JSON: `/home/asus/SEDD-TakeHome/outputs/stage14_post_preference_eval/metrics/stage14_post_preference_eval_metrics.json`
- Report MD: `/home/asus/SEDD-TakeHome/outputs/stage14_post_preference_eval/reports/stage14_post_preference_eval_report.md`
- Raw samples: `/home/asus/SEDD-TakeHome/outputs/stage14_post_preference_eval/raw_samples`
- Stage folder: `/home/asus/SEDD-TakeHome/outputs/stage14_post_preference_eval`

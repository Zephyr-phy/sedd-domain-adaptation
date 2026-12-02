# Stage 12: Preference Pair Filtering Report

Generated at: `2026-07-06T17:17:46`

## 1. Goal

This stage filters Stage 11 preference pairs into a cleaner and stronger preference dataset. It does not modify model weights. The purpose is to prepare a safer input for later RL-lite or preference self-training.

## 2. Summary

- Stage 11 total pairs: `64`
- Strong pairs kept: `64`
- Train pairs: `57`
- Dev pairs: `7`
- Cross-model pairs: `24`
- Same-model pairs: `40`
- Unique chosen texts: `7`
- Unique rejected texts: `16`

## 3. Chosen Model Counts

- `domain_sft_v2_120`: `42`
- `domain_sft_v2_240`: `22`

## 4. Score Margin Summary

- mean: `311.51542603235896`
- median: `304.86323556467266`
- min: `267.26010740194806`
- max: `379.1417985686174`

## 5. Top Strong Preference Pairs

| rank | chosen model | rejected model | margin | chosen words | rejected words | cross model |
|---:|---|---|---:|---:|---:|---|
| 1 | domain_sft_v2_120 | domain_sft_v2_120 | 379.142 | 754 | 673 | False |
| 2 | domain_sft_v2_120 | domain_sft_v2_120 | 379.142 | 750 | 673 | False |
| 3 | domain_sft_v2_240 | domain_sft_v2_120 | 377.208 | 684 | 673 | True |
| 4 | domain_sft_v2_120 | domain_sft_v2_120 | 366.207 | 754 | 700 | False |
| 5 | domain_sft_v2_120 | domain_sft_v2_120 | 366.207 | 750 | 700 | False |
| 6 | domain_sft_v2_240 | domain_sft_v2_120 | 364.273 | 684 | 700 | True |
| 7 | domain_sft_v2_120 | domain_sft_v2_120 | 361.345 | 754 | 573 | False |
| 8 | domain_sft_v2_120 | domain_sft_v2_120 | 361.345 | 750 | 573 | False |
| 9 | domain_sft_v2_240 | domain_sft_v2_120 | 359.411 | 684 | 573 | True |
| 10 | domain_sft_v2_120 | domain_sft_v2_120 | 358.191 | 754 | 708 | False |
| 11 | domain_sft_v2_120 | domain_sft_v2_120 | 358.191 | 750 | 708 | False |
| 12 | domain_sft_v2_120 | domain_sft_v2_120 | 356.911 | 754 | 754 | False |

## 6. Interpretation

The filtered dataset is more suitable for preference-based optimization than raw Stage 11 pairs. Same-model pairs are useful for teaching the model which samples are better under the same checkpoint. Cross-model pairs are useful for comparing checkpoints, but the final checkpoint choice should still combine held-out loss, seed robustness, reward ablation, and qualitative inspection.

## 7. Limitation

These preference labels are still weak labels because they are generated from a handcrafted reward function. They should be used as lightweight preference supervision, not as human preference ground truth.

## 8. Recommended Next Step

Use the strong chosen texts or strong chosen/rejected pairs for Stage 13. The safest next experiment is chosen-only preference self-training from both `domain_sft_v2_120` and `domain_sft_v2_240`, then compare held-out loss and generation diagnostics again.

## 9. Rollback

This stage does not modify previous checkpoints. To remove this stage, delete:

`/home/asus/SEDD-TakeHome/outputs/stage12_preference_filter`

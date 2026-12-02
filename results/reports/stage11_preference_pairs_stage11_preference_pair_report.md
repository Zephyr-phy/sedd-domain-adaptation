# Stage 11: Preference Pair Construction Report

Generated at: `2026-07-06T17:00:34`

## 1. Goal

This stage converts reward-ranked generated samples into chosen/rejected preference pairs. It does not update model weights. It prepares data for later RL-lite or preference-based self-training.

## 2. Dataset Summary

- raw candidates found: `65`
- usable candidates: `65`
- preference pairs: `64`
- train pairs: `57`
- dev pairs: `7`

## 3. Chosen Model Counts

- `domain_sft_v2_120`: `42` chosen pairs
- `domain_sft_v2_240`: `22` chosen pairs

## 4. Score Margin Summary

- mean: `311.51542603235896`
- median: `304.86323556467266`
- min: `267.26010740194806`
- max: `379.1417985686174`

## 5. Top Preference Pairs

| pair | chosen model | rejected model | chosen score | rejected score | margin |
|---:|---|---|---:|---:|---:|
| 1 | domain_sft_v2_120 | domain_sft_v2_120 | 445.219 | 66.078 | 379.142 |
| 17 | domain_sft_v2_120 | domain_sft_v2_120 | 445.219 | 66.078 | 379.142 |
| 33 | domain_sft_v2_240 | domain_sft_v2_120 | 443.285 | 66.078 | 377.208 |
| 2 | domain_sft_v2_120 | domain_sft_v2_120 | 445.219 | 79.012 | 366.207 |
| 18 | domain_sft_v2_120 | domain_sft_v2_120 | 445.219 | 79.012 | 366.207 |
| 34 | domain_sft_v2_240 | domain_sft_v2_120 | 443.285 | 79.012 | 364.273 |
| 3 | domain_sft_v2_120 | domain_sft_v2_120 | 445.219 | 83.875 | 361.345 |
| 19 | domain_sft_v2_120 | domain_sft_v2_120 | 445.219 | 83.875 | 361.345 |
| 35 | domain_sft_v2_240 | domain_sft_v2_120 | 443.285 | 83.875 | 359.411 |
| 4 | domain_sft_v2_120 | domain_sft_v2_120 | 445.219 | 87.029 | 358.191 |

## 6. Interpretation

A preference pair is useful when the chosen candidate has a clearly higher reward score than the rejected candidate. The pair construction step is a bridge between simple reward-guided reranking and actual preference optimization. If the same model repeatedly appears as the chosen side, it provides evidence that the checkpoint is a strong base model for RL-lite training.

## 7. Limitations

The chosen/rejected labels are generated from a handcrafted reward function, not from human annotation. Therefore, the dataset should be treated as weak preference supervision. Before full RL, it is safer to run lightweight preference self-training and compare generation diagnostics again.

## 8. Rollback

This stage does not modify previous checkpoints. To remove this stage, delete:

`/home/asus/SEDD-TakeHome/outputs/stage11_preference_pairs`

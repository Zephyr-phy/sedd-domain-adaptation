# Stage 10: Reward Function Ablation Report

Generated at: `2026-07-06T16:31:32`

## 1. Goal

This stage tests whether the reward-guided generation result is stable under different reward definitions.

It reuses Stage 9 candidates and does not update model weights.

## 2. Input

- Raw candidate directory: `/home/asus/SEDD-TakeHome/outputs/stage9_reward_candidates/raw_candidates`
- Number of candidates: `64`

## 3. Reward Functions

- `balanced_reward`
- `keyword_heavy_reward`
- `off_topic_strict_reward`
- `anti_repetition_reward`
- `clean_symbol_reward`
- `coherence_proxy_reward`

## 4. Top-1 Candidate by Reward Function

| reward function | top model | seed | score |
|---|---|---:|---:|
| balanced_reward | domain_sft_v2_240 | 3013 | 481.2853 |
| keyword_heavy_reward | domain_sft_v2_240 | 3013 | 866.0690 |
| off_topic_strict_reward | domain_sft_v2_240 | 3013 | 465.7747 |
| anti_repetition_reward | domain_sft_v2_240 | 3013 | 369.9751 |
| clean_symbol_reward | domain_sft_v2_240 | 3013 | 459.9200 |
| coherence_proxy_reward | domain_sft_v2_240 | 3013 | 369.8649 |

## 5. Model Top-1 Counts

| model | top-1 count |
|---|---:|
| domain_sft_v2_240 | 6 |

## 6. Model Top-10 Counts Across All Reward Variants

| model | top-10 appearances |
|---|---:|
| domain_sft_v2_240 | 36 |
| domain_sft_v2_120 | 24 |

## 7. Aggregate Score by Model and Reward

| reward | model | n | mean | std | min | max |
|---|---|---:|---:|---:|---:|---:|
| balanced_reward | domain_sft_v2_240 | 32 | 280.7321 | 70.1599 | 141.3124 | 481.2853 |
| balanced_reward | domain_sft_v2_120 | 32 | 215.9313 | 92.2667 | 76.0775 | 455.2193 |
| keyword_heavy_reward | domain_sft_v2_240 | 32 | 500.8735 | 127.7023 | 252.4198 | 866.0690 |
| keyword_heavy_reward | domain_sft_v2_120 | 32 | 382.6421 | 165.8741 | 134.3541 | 806.8648 |
| off_topic_strict_reward | domain_sft_v2_240 | 32 | 247.3408 | 73.1201 | 98.4742 | 465.7747 |
| off_topic_strict_reward | domain_sft_v2_120 | 32 | 193.5352 | 93.2351 | 60.6156 | 439.8856 |
| anti_repetition_reward | domain_sft_v2_240 | 32 | 197.0108 | 60.7751 | 77.8999 | 369.9751 |
| anti_repetition_reward | domain_sft_v2_120 | 32 | 140.1696 | 79.7847 | 14.3929 | 343.7270 |
| clean_symbol_reward | domain_sft_v2_240 | 32 | 259.8757 | 70.1814 | 120.3284 | 459.9200 |
| clean_symbol_reward | domain_sft_v2_120 | 32 | 194.1459 | 92.6612 | 52.2133 | 434.0761 |
| coherence_proxy_reward | domain_sft_v2_240 | 32 | 217.4032 | 52.3882 | 112.5703 | 369.8649 |
| coherence_proxy_reward | domain_sft_v2_120 | 32 | 170.7507 | 68.7515 | 64.8936 | 348.4179 |

## 8. Robust Top Candidates

A candidate is more robust if it appears in the top 10 under several different reward functions.

| candidate | model | seed | top10 appearances | domain hits | target hits | off-topic hits | repetition | symbol ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| domain_sft_v2_240::seed3013 | domain_sft_v2_240 | 3013 | 6 | 67 | 27 | 0 | 0.4979 | 0.0168 |
| domain_sft_v2_120::seed2001 | domain_sft_v2_120 | 2001 | 6 | 93 | 11 | 0 | 0.5332 | 0.0157 |
| domain_sft_v2_120::seed2027 | domain_sft_v2_120 | 2027 | 6 | 74 | 15 | 1 | 0.4428 | 0.0125 |
| domain_sft_v2_240::seed3005 | domain_sft_v2_240 | 3005 | 6 | 65 | 20 | 2 | 0.4968 | 0.0125 |
| domain_sft_v2_120::seed2007 | domain_sft_v2_120 | 2007 | 6 | 44 | 25 | 0 | 0.4713 | 0.0158 |
| domain_sft_v2_240::seed3020 | domain_sft_v2_240 | 3020 | 6 | 62 | 14 | 0 | 0.4571 | 0.0113 |
| domain_sft_v2_120::seed2029 | domain_sft_v2_120 | 2029 | 6 | 68 | 10 | 0 | 0.4858 | 0.0124 |
| domain_sft_v2_240::seed3027 | domain_sft_v2_240 | 3027 | 6 | 53 | 17 | 0 | 0.4753 | 0.0122 |
| domain_sft_v2_240::seed3021 | domain_sft_v2_240 | 3021 | 5 | 62 | 14 | 1 | 0.4755 | 0.0193 |
| domain_sft_v2_240::seed3011 | domain_sft_v2_240 | 3011 | 5 | 63 | 13 | 1 | 0.4347 | 0.0126 |
| domain_sft_v2_240::seed3029 | domain_sft_v2_240 | 3029 | 1 | 69 | 8 | 0 | 0.4702 | 0.0116 |
| domain_sft_v2_240::seed3026 | domain_sft_v2_240 | 3026 | 1 | 71 | 7 | 0 | 0.4745 | 0.0128 |

## 9. Interpretation

- If the same model dominates both top-1 and top-10 counts across reward variants, that model is a stronger base for later reward-guided generation.
- If the top candidate changes dramatically between reward variants, the reward function is not yet robust enough for full RL.
- If keyword-heavy reward selects different candidates from anti-repetition or off-topic-strict reward, then the system may be vulnerable to reward hacking.
- A good next step is to choose a base checkpoint using both aggregate stability and qualitative inspection, not single-sample reward alone.

## 10. Recommended Next Step

If the ablation is stable, proceed to Stage 11: expanded candidate generation or RL-lite preference self-training.

If the ablation is unstable, improve the reward function before RL by adding stronger coherence penalties or human preference labels.

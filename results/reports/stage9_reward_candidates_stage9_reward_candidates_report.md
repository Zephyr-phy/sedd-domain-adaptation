# Stage 9: Expanded Reward-Guided Candidate Selection Report

Generated at: `2026-07-06T16:26:11`

## 1. Goal

This stage expands reward-guided generation by sampling many conditional candidates and selecting outputs with a hand-designed reward function.

Unlike full RL, this stage does not update model weights. It is a safer intermediate step similar to rejection sampling or reward-guided reranking.

## 2. Aggregate Results

| model | n | mean reward | std reward | mean domain hits | mean target hits | mean off-topic hits | mean repetition | mean symbol ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| domain_sft_v2_120 | 32 | 191.1813 | 88.4069 | 37.59 | 6.25 | 0.25 | 0.4708 | 0.0189 |
| domain_sft_v2_240 | 32 | 249.4821 | 67.7597 | 49.34 | 8.00 | 0.66 | 0.4655 | 0.0143 |

## 3. Top 10 Candidates

| rank | model | seed | reward | domain hits | target hits | off-topic hits | repetition | symbol ratio |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | domain_sft_v2_120 | 2001 | 445.2193 | 92 | 11 | 0 | 0.5332 | 0.0157 |
| 2 | domain_sft_v2_240 | 3013 | 443.2853 | 65 | 24 | 0 | 0.4979 | 0.0168 |
| 3 | domain_sft_v2_120 | 2027 | 374.8080 | 73 | 12 | 1 | 0.4428 | 0.0125 |
| 4 | domain_sft_v2_120 | 2007 | 364.9339 | 43 | 25 | 0 | 0.4713 | 0.0158 |
| 5 | domain_sft_v2_240 | 3005 | 355.5680 | 61 | 17 | 2 | 0.4968 | 0.0125 |
| 6 | domain_sft_v2_240 | 3020 | 338.0114 | 58 | 14 | 0 | 0.4571 | 0.0113 |
| 7 | domain_sft_v2_120 | 2029 | 332.2330 | 67 | 9 | 0 | 0.4858 | 0.0124 |
| 8 | domain_sft_v2_240 | 3026 | 324.8873 | 69 | 7 | 0 | 0.4745 | 0.0128 |
| 9 | domain_sft_v2_240 | 3011 | 323.2874 | 58 | 13 | 1 | 0.4347 | 0.0126 |
| 10 | domain_sft_v2_240 | 3021 | 320.5035 | 56 | 14 | 1 | 0.4755 | 0.0193 |

## 4. Best Candidate

- model: `domain_sft_v2_120`
- seed: `2001`
- reward score: `445.2193`
- saved text: `/home/asus/SEDD-TakeHome/outputs/stage9_reward_candidates/reports/best_reward_candidate.txt`

```text
Score entropy is 0.01 since we fit the max to the expected curve fits for. Thus learning the confidence fit of the log co as biased:

2_{n} [32] is close to the rule, shading ,

: "The probability we obtain over a activity is so wide that incomplete “tests“ are limited to those averages. A polarization, which is one side tendency of Equation Marxism [3] is to formulate the distribution of entropy how random one can find an approximate rate estimate. These rate probabilities (the usual values of the input probability) usually represent the norm. As an example of this we consider using the average of the frequency diversity for assessing an environment in an environment, since most scores would likely have min or no input signal or problems".[14] In our performance simulation, we can use the Principle of General Intelligence.�s perfect P-IR (True life approximation) in terms of the uncertainty of random the entropy distribution which is given in the circle. For example, satisfactory entropy would be Pt of low= 6.0 modes and high=3 modes for a period of 78.4 h. According to this basic assumption, we can fit that however a possible space include interval and a Probable Error Rate INDUCT to find a probability for each electric function by a random value of T e.g. for data such as CLs per second, etc., exploring n^e. This trend gives us an ideal interval, i.e. = 35.1, 84.0 = 131.2 so on. Show window 51.8 = 19.1

 season statistics

If a given test performed with SFN and a probabili
```

## 5. Interpretation

- If the best candidates mostly come from one checkpoint, that checkpoint should be used as the main base model for the next stage.
- If reward-selected outputs show lower off-topic drift than ordinary conditional outputs, the reward-guided route is useful.
- If the selected outputs only repeat keywords without better coherence, the reward function needs improvement before full RL.

## 6. Next Recommended Step

The next recommended stage is reward-function ablation: compare several reward definitions and check whether they select similar or different candidates.

Possible reward variants:

1. keyword-heavy reward
2. repetition-penalty-heavy reward
3. off-topic-penalty-heavy reward
4. balanced reward

After reward-function ablation, the project can move to RL-lite / preference self-training.

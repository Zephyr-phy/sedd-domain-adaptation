# Technical Notes and Decision Rationale

## 1. Why the project did not stop at one fine-tuning run

A single lower loss value is not enough to prove that a discrete diffusion language model improved. The model may overfit a tiny dataset or produce repetitive text.

Therefore, the project evaluates the model from several angles:

- held-out score-entropy loss,
- training-step ablation,
- random-seed robustness,
- conditional generation quality,
- off-topic drift,
- repetition ratio,
- symbol/noise ratio,
- reward-guided candidate ranking,
- reward-function ablation,
- preference-pair construction,
- preference-contrastive proxy training.

## 2. Why `domain_sft_v2_240` is the main stable checkpoint

The 240-step model is selected as the main checkpoint because it performs well across several tests rather than only one metric.

The 120-step checkpoint sometimes has strong individual candidates, but the 240-step checkpoint is more robust under reward-function ablation and conditional generation diagnostics.

The 300-step checkpoint does not clearly outperform 240-step training, which suggests that more training is not automatically better under a small data budget.

## 3. What the reward-guided stages mean

Reward-guided generation does not directly train the model. It generates many candidates and then uses a scoring function to select better outputs.

This is useful because it adds controllability after SFT without changing model weights.

The reward function checks simple signals such as:

- target domain terms,
- score entropy / discrete diffusion keywords,
- off-topic words,
- repetition,
- symbol noise,
- basic coherence proxies.

This is not human alignment. It is a lightweight engineering approximation of preference ranking.

## 4. What the preference stages mean

The preference stages convert reward-ranked outputs into chosen/rejected examples.

These pairs can then be used for preference-style optimization.

Because the labels come from a hand-designed reward function, they are weak preference labels. They are useful for demonstrating the RL/preference learning route, but not enough to claim fully human-aligned RL.

## 5. What Stage 16B did

Stage 16B implements a DPO-style preference-contrastive proxy for SEDD.

Autoregressive DPO usually compares log-probabilities of chosen and rejected answers. SEDD is a discrete diffusion model, so the implementation uses score-entropy loss as a practical proxy.

The goal is:

- reduce loss on chosen samples,
- keep or increase relative loss on rejected samples,
- create a larger rejected-minus-chosen gap.

The GPU rerun produced a strong improvement in this proxy objective.

## 6. Why full RL is harder

Full RL for a discrete diffusion language model is harder than for a standard autoregressive model because:

1. generation happens through a denoising process rather than left-to-right token prediction,
2. token-level log-probabilities are not exposed in the same simple way,
3. the reward should ideally apply to the whole denoising trajectory or final sample,
4. on-policy sampling is expensive,
5. KL regularization to the base model is needed to avoid reward hacking,
6. the reward model should ideally be learned or human-validated.

For this reason, the current project presents DPO-style proxy training as an exploratory extension.

## 7. Future Work

Recommended future extensions:

1. fix and complete Stage 17 generation diagnostics for the DPO-proxy checkpoint,
2. compare `domain_sft_v2_240` and Stage 16B with human inspection,
3. implement candidate scaling with 64/128/256 candidates,
4. add sequence-length ablation, such as 64 / 128 / 256,
5. improve reward v3 with stronger coherence and anti-repetition terms,
6. train a small learned reward model from preference pairs,
7. implement DPO-style training with a frozen reference model,
8. explore masked diffusion / LLaDA-style SFT,
9. test MDLM-style simplified objectives,
10. explore block diffusion or flexible-length generation.

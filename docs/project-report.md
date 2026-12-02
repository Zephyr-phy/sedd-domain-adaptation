# Project Report: SEDD Domain Adaptation and Preference-guided Extension

## Abstract

This project implements a compact research pipeline for adapting a score-entropy discrete diffusion language model to a technical domain. The work includes supervised fine-tuning, held-out score-entropy evaluation, training-step ablation, seed robustness, reward-guided generation, reward-function ablation, preference-pair construction, and a lightweight DPO-style preference-contrastive proxy training stage.

The strongest stable model is `domain_sft_v2_240`. Preference-based training is implemented as an exploratory extension and shows promising proxy improvements, but it is not treated as the final model without additional held-out generation verification.

## Stage Summary

### Stage 1: Baseline Understanding and Setup

The original SEDD model was inspected and used as the baseline. Baseline generation showed English-like output but frequent off-topic drift.

### Stage 2: Mini-SFT

A small supervised fine-tuning experiment was implemented to verify the full training pipeline. It reduced held-out evaluation loss compared with the baseline.

### Stage 3: Domain-SFT-v2 Dataset and Training

The dataset was changed from generic small SFT examples to domain-specific technical text about score entropy and discrete diffusion. This became the main adaptation method.

### Stage 4: Generation Quality Comparison

Baseline, mini-SFT, domain-SFT, conditional generation, and reward-guided outputs were compared using both loss and simple generation diagnostics.

### Stage 5-6: Evaluation Refinement

The evaluation pipeline was refined to avoid relying on a single noisy loss run. The project moved toward controlled held-out evaluation, generation diagnostics, and safer checkpoint selection.

### Stage 7: Training-step Ablation

Domain-SFT was tested at multiple training lengths: 120, 180, 240, and 300 steps. The result showed that longer training is not automatically better.

### Stage 8: Seed Robustness

Different random seeds were used to check whether generation quality remains stable. This avoids choosing a checkpoint based on one lucky sample.

### Stage 9: Expanded Reward-guided Candidate Selection

Many conditional candidates were sampled and ranked using a hand-designed reward function. This tested whether the model can produce useful outputs when candidate scaling is used.

### Stage 10: Reward-function Ablation

Several reward variants were tested to check whether the same model remains strong when the reward definition changes. `domain_sft_v2_240` was the strongest aggregate choice.

### Stage 11: Preference-pair Construction

Reward-ranked candidates were converted into chosen/rejected pairs. This created weak preference data for later preference optimization.

### Stage 12: Preference-pair Filtering

Preference pairs were filtered to keep stronger and cleaner training examples. This reduces the risk of training on noisy pairs.

### Stage 13: Preference Self-training

Chosen-only preference self-training was tested. The result showed that preference-driven training can help in some settings, but it must be evaluated carefully because it can overfit.

### Stage 14: Preference Checkpoint Evaluation

Preference-trained checkpoints were compared against the domain-SFT checkpoint using generation diagnostics. The safer conclusion was to keep `domain_sft_v2_240` as the main stable checkpoint.

### Stage 15: Final Checkpoint Decision

The project selected `domain_sft_v2_240` as the main checkpoint and kept preference/RL-style work as an exploratory extension.

### Stage 16A: DPO Proxy Preflight

The codebase was inspected to identify where score-entropy losses and training interfaces could support a DPO-style preference objective.

### Stage 16B: DPO-style Preference-contrastive Proxy Training

A lightweight preference-contrastive objective was implemented using score-entropy loss as a proxy preference signal. The GPU run improved the chosen/rejected loss separation substantially.

### Stage 17: DPO-proxy Evaluation

The Stage 16B checkpoint was evaluated against the stable 240-step domain-SFT checkpoint. Held-out loss evaluation completed successfully; generation diagnostic analysis required a small regex fix and should be rerun before treating Stage 16B as the final model.

## Final Conclusion

The strongest safe deliverable is not a single model checkpoint, but a complete experimental pipeline showing:

- baseline evaluation,
- supervised domain adaptation,
- training-step ablation,
- seed robustness,
- reward-guided generation,
- reward-function ablation,
- preference-pair construction,
- DPO-style proxy preference optimization.

The final stable model is `domain_sft_v2_240`. The preference route is a promising extension and should be presented as exploratory rather than fully completed RL.

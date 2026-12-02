# Stage 15: Final Checkpoint Decision and Integrated Experiment Report
Generated at: `2026-07-06T18:33:16`

## 1. Final Decision
The final recommended checkpoint is:

```text
domain_sft_v2_240
/home/asus/SEDD-TakeHome/outputs/domain_sft_v2_steps240/hf_model
```

The backup checkpoint is:

```text
domain_sft_v2_120
/home/asus/SEDD-TakeHome/outputs/domain_sft_v2/hf_model
```

The preference-trained checkpoint is kept as an experimental result, but it is **not** selected as the final main model:

```text
preference_from_240
/home/asus/SEDD-TakeHome/outputs/stage13_preference_self_train/models/preference_sft_from_240/hf_model
```

## 2. Why domain_sft_v2_240 is selected
- It is the strongest current checkpoint in post-preference conditional generation diagnostics.
- It remains competitive after training-step ablation and seed robustness checks.
- It is more stable than choosing a single reward-selected sample.
- Preference self-training improved some internal signals, but did not yet consistently outperform domain-SFT in generation quality.

## 3. Stage-by-Stage Explanation

### Stage 1: Task Understanding and Environment Setup
Read the take-home requirement, prepared WSL/Conda/CUDA/PyTorch environment, and clarified that the project should demonstrate understanding, implementation, evaluation, and innovation around discrete diffusion language models.

### Stage 2: Baseline SEDD Generation and Loss Evaluation
Loaded the original SEDD small model, generated baseline samples, and measured held-out score-entropy loss. This established the starting point before any fine-tuning.

### Stage 3: Mini-SFT Pipeline
Built a tiny supervised fine-tuning pipeline using short target-domain texts. This verified that the model can be fine-tuned locally and that the training/evaluation scripts work.

### Stage 4: Model Comparison Report
Compared baseline SEDD, mini-SFT, domain-SFT, and reward-guided outputs using both loss and simple text diagnostics. This showed that SFT strongly reduces evaluation loss, but loss alone is not enough.

### Stage 5: Reward-Guided Prototype
Introduced the idea of sampling multiple candidates and ranking them with a hand-designed reward function. This did not update model weights; it only selected better outputs after generation.

### Stage 6: Domain-SFT-v2 Refinement
Improved the domain-specific SFT setup by using more targeted technical text around score entropy, graph structure, denoising, diffusion, and discrete language modeling.

### Stage 7: Training-Step Ablation
Compared 120, 180, 240, and 300-step domain-SFT checkpoints. This tested whether longer training actually improves held-out loss or starts to overfit.

### Stage 8: Seed Robustness
Generated samples under multiple random seeds to test whether model quality is stable or only good for one lucky sample.

### Stage 9: Expanded Reward-Guided Candidate Selection
Generated many conditional candidates and ranked them with a hand-designed reward function based on domain terms, target words, off-topic terms, repetition, and symbol/noise ratio.

### Stage 10: Reward Function Ablation
Tested several reward variants to see whether candidate selection is robust or overly dependent on one manually designed scoring formula.

### Stage 11: Preference Pair Construction
Converted reward-ranked samples into chosen/rejected preference pairs. This prepared weak preference data for later preference-style training.

### Stage 12: Preference Pair Filtering
Filtered preference pairs to keep stronger and cleaner chosen/rejected contrasts, reducing noisy weak pairs before self-training.

### Stage 13: Preference Self-Training
Fine-tuned from domain-SFT checkpoints using chosen preference texts. This is not full RL; it is a lightweight preference/self-training approximation.

### Stage 14: Post-Preference Generation Evaluation
Generated and evaluated samples from the preference-trained checkpoints and compared them with domain-SFT-v2. This showed that preference training did not yet beat domain_sft_v2_240.

### Stage 15: Final Checkpoint Decision
Freezes the current experimental conclusion: use domain_sft_v2_240 as the main checkpoint, keep preference/RL-style work as an exploratory extension, and generate a consolidated report.

## 4. Important Experimental Finding
The main finding is not simply that fine-tuning reduces loss. The stronger finding is that model selection for discrete diffusion language models should combine:

1. held-out score-entropy loss,
2. conditional generation quality,
3. seed robustness,
4. reward-function robustness,
5. qualitative text inspection.

This is important because a checkpoint can have lower loss but still generate less useful text.

## 5. Reward and Preference Route Interpretation
The reward-guided route is partially completed rather than fully completed because the project currently uses a hand-designed reward function. This reward can rank generated candidates, but it is not a learned human preference model and it does not directly update model weights during generation. Stage 13 performs lightweight preference self-training, but this is still not full reinforcement learning. Therefore, this route should be described as a safe RL-style exploration, rejection-sampling-style ranking, or weak preference optimization prototype.

## 6. Why not select preference_from_240 as final model?
The preference-trained model is useful as an experimental extension, but Stage 14 shows that it does not yet beat domain_sft_v2_240 in conditional generation quality. This means the current preference data is probably too small and too weak, because it is generated from the hand-designed reward function rather than real human preference labels. It may also encourage the model to over-optimize simple reward features such as keyword count instead of real coherence.

## 7. What this project can claim as innovation
- Implemented a local SEDD fine-tuning and evaluation pipeline.
- Added domain-specific supervised fine-tuning for score-entropy/discrete-diffusion style text.
- Built training-step ablation instead of blindly using the longest run.
- Added seed robustness testing for generation stability.
- Added reward-guided candidate ranking as a lightweight alternative to full RL.
- Tested reward function ablation to check whether the reward choice is robust.
- Constructed weak preference pairs from reward-ranked samples.
- Tested preference self-training and then rejected it as the final checkpoint when post-training generation quality did not improve.

## 8. Recommended next technical step
The next technical stage should not be full RL immediately. The safer next step is to build final visualizations and a static demo page around the selected domain_sft_v2_240 checkpoint, while keeping the preference/RL route as a documented extension. If more technical work is desired, the best next experiment is to improve the reward function with stronger coherence penalties or a small human-labeled preference set.

## 9. Rollback
Stage 15 does not modify previous checkpoints. To delete only this stage:

```bash
rm -rf /home/asus/SEDD-TakeHome/outputs/stage15_checkpoint_decision
```

## 10. Files found from previous stages
- `stage4_comparison_report`: `/home/asus/SEDD-TakeHome/outputs/stage4_analysis/stage4_comparison_report.md`
- `stage4_comparison_metrics`: `/home/asus/SEDD-TakeHome/outputs/stage4_analysis/stage4_comparison_metrics.json`
- `stage7_ablation_report`: `/home/asus/SEDD-TakeHome/outputs/stage7_ablation/seeded_eval_step_ablation.md`
- `stage7_ablation_metrics`: `/home/asus/SEDD-TakeHome/outputs/stage7_ablation/seeded_eval_step_ablation.json`
- `stage8_seed_report`: `/home/asus/SEDD-TakeHome/outputs/stage8_seed_robustness/reports/stage8_seed_robustness_report.md`
- `stage8_seed_metrics`: `/home/asus/SEDD-TakeHome/outputs/stage8_seed_robustness/metrics/stage8_seed_robustness_metrics.json`
- `stage9_reward_report`: `/home/asus/SEDD-TakeHome/outputs/stage9_reward_candidates/reports/stage9_reward_candidates_report.md`
- `stage9_reward_metrics`: `/home/asus/SEDD-TakeHome/outputs/stage9_reward_candidates/metrics/stage9_reward_candidate_metrics.json`
- `stage10_reward_ablation_report`: `/home/asus/SEDD-TakeHome/outputs/stage10_reward_ablation/reports/stage10_reward_ablation_report.md`
- `stage10_reward_ablation_metrics`: `/home/asus/SEDD-TakeHome/outputs/stage10_reward_ablation/metrics/stage10_reward_ablation_metrics.json`
- `stage11_preference_report`: `/home/asus/SEDD-TakeHome/outputs/stage11_preference_pairs/reports/stage11_preference_pair_report.md`
- `stage11_preference_metrics`: `/home/asus/SEDD-TakeHome/outputs/stage11_preference_pairs/metrics/stage11_preference_pair_metrics.json`
- `stage12_filter_report`: `/home/asus/SEDD-TakeHome/outputs/stage12_preference_filter/reports/stage12_preference_filter_report.md`
- `stage12_filter_metrics`: `/home/asus/SEDD-TakeHome/outputs/stage12_preference_filter/metrics/stage12_preference_filter_metrics.json`
- `stage13_pref_train_report`: `/home/asus/SEDD-TakeHome/outputs/stage13_preference_self_train/reports/stage13_preference_self_train_report.md`
- `stage13_pref_train_metrics`: `/home/asus/SEDD-TakeHome/outputs/stage13_preference_self_train/metrics/stage13_preference_self_train_metrics.json`
- `stage14_post_pref_report`: `/home/asus/SEDD-TakeHome/outputs/stage14_post_preference_eval/reports/stage14_post_preference_eval_report.md`
- `stage14_post_pref_metrics`: `/home/asus/SEDD-TakeHome/outputs/stage14_post_preference_eval/metrics/stage14_post_preference_eval_metrics.json`

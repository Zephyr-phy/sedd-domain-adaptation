# Experiment summary and evidence guide

## Question and approach

The project asks whether a small, synthetic technical-text corpus can adapt a pretrained SEDD checkpoint, and whether reward-guided ranking or a preference-contrastive proxy improves downstream behaviour. The recovered ZIP includes training code, stage reports, metrics, and sample outputs. The model checkpoints themselves were deliberately omitted from that HR submission package.

## Reported findings

| Evaluation protocol | Model | Mean held-out loss | Standard deviation |
| --- | --- | ---: | ---: |
| Earlier seeded ablation | Baseline SEDD small | 987.47 | — |
| Earlier seeded ablation | Domain-SFT 240 | 234.75 | — |
| Later unified retest | Domain-SFT 240 | 58.2 | 35.0 |
| Later unified retest | DPO proxy | 108.7 | 49.0 |

The two protocols use different evaluation pipelines; values across them are **not directly comparable**. In the earlier ablation, the 120-step model had lower loss than 240-step (232.64 versus 234.75). The 240-step model was selected after considering later diagnostics and robustness, not because it won every metric. Refer to the source reports and JSON files before citing individual numbers.

The Stage 16B report gives a mean chosen loss reduction from 37.83 to 6.06 and an increase in rejected-minus-chosen loss gap from 5.56 to 45.39. The labels came from a hand-designed reward. The Stage 17 evaluation and later report did not establish better human-readable generation for the proxy model.

## Evidence map

- `results/metrics/domain_sft_v2_steps240_train_log.jsonl`: selected fine-tuning log.
- `results/metrics/stage8*` to `stage17*`: seed, reward, preference, and DPO proxy metrics.
- `results/reports/`: accompanying stage narratives and caveats.
- `results/samples/`: selected generated candidates, including visibly imperfect text.
- `src/`: selected implementation files. Stage 11 pair generation and Stage 14 evaluation drivers are missing from the ZIP; their outputs and reports are included.

## Interpretation

This is a small-data research exercise. Its generated text can be incoherent despite lower loss. Reward functions may select keyword-heavy or superficially on-topic text, and automatic readability proxies may be optimistic. A stronger claim about generation would require checkpoint access, a unified retest, and blinded human ratings of coherence, relevance, and fluency.

## References

Lou, A., Meng, C., and Ermon, S. *Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution*. ICML 2024, arXiv:2310.16834. [Official code](https://github.com/louaaron/Score-Entropy-Discrete-Diffusion).

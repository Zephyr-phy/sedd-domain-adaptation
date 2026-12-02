# Experiment summary

## Research question

Can small-scale domain supervised fine-tuning improve a pretrained Score-Entropy Discrete Diffusion model on held-out domain text, and do reward-guided selection or a preference-contrastive proxy help further?

## Workflow described in the source report

The author reports baseline sampling, a mini fine-tuning run, domain supervised fine-tuning at 120/180/240/300 steps, seed checks, reward-guided candidate ranking, weakly supervised preference pairs, a DPO-style proxy, and a subsequent unified evaluation. This summary reports the source document's conclusions; scripts and raw logs were absent from the supplied project directory.

## Selected reported results

| Unified retest model | Mean held-out loss | Standard deviation |
| --- | ---: | ---: |
| Domain-SFT 240 | 58.2 | 35.0 |
| 180 seed1801 | 77.9 | 71.4 |
| 180 seed1805 | 81.0 | 43.6 |
| Domain-SFT 300 | 94.9 | 36.7 |
| DPO-proxy | 108.7 | 49.0 |

The report also gives earlier, non-unified figures (baseline 987.5, mini-SFT 287.8, Domain-SFT 240 244.3, DPO-proxy 234.6). Because the evaluation pipeline changed, those figures should not be put on the same scale as the unified retest. The earlier numbers are retained only as historical context.

The report says the DPO-style proxy reduced chosen loss from 37.8 to 6.1 and increased the rejected-minus-chosen gap from 5.6 to 45.4. Its generation diagnostic was weaker than the selected 240-step model. The preference labels came from a hand-written reward and were not human preferences.

## Interpretation and limits

Lower held-out loss does not establish readable or useful generated text. The source report identifies overfitting to domain terms, seed sensitivity, inconsistent early evaluation protocols, and an overly optimistic automatic readability proxy. The preferred next validation step is blinded human assessment of coherence, relevance, and fluency on representative samples.

## Reproducibility inventory

Present in the supplied material: a narrative technical report, presentation, paper PDF, upstream official repository snapshot, and a setup README. Absent or empty: author training/evaluation scripts, dataset files, saved checkpoints, generated samples, training log, and loss curve. The upstream snapshot and paper are excluded from this repository; use the linked original publication and codebase instead.

## References

Lou, A., Meng, C., and Ermon, S. *Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution*. ICML 2024, arXiv:2310.16834. Official code: https://github.com/louaaron/Score-Entropy-Discrete-Diffusion.

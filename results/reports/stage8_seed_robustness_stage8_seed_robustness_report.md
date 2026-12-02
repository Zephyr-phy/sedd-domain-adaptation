# Stage 8: Seed Robustness Report

Generated at: `2026-07-06T16:06:42`

## 1. Goal

This stage checks whether selected domain-SFT checkpoints remain stable across different random seeds.

The evaluation focuses on generation stability rather than training loss alone.

## 2. Compared Models

- `domain_sft_v2_120`
- `domain_sft_v2_240`

## 3. Aggregate Diagnostics

| model/mode | n | mean diagnostic | std diagnostic | mean domain hits | mean off-topic hits | mean repetition | mean symbol ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| domain_sft_v2_120::conditional | 5 | 115.5517 | 44.9390 | 30.00 | 0.20 | 0.4907 | 0.0161 |
| domain_sft_v2_120::unconditional | 5 | -29.0996 | 40.1105 | 2.20 | 4.00 | 0.4359 | 0.0196 |
| domain_sft_v2_240::conditional | 5 | 149.5114 | 73.5518 | 37.40 | 0.60 | 0.4696 | 0.0159 |
| domain_sft_v2_240::unconditional | 5 | -13.0009 | 37.8033 | 4.00 | 2.40 | 0.4110 | 0.0201 |

## 4. Per-Seed Diagnostics

| model | mode | seed | words | domain hits | topic hits | off-topic hits | repetition | symbol ratio | diagnostic score |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| domain_sft_v2_120 | conditional | 0 | 707 | 35 | 16 | 0 | 0.4710 | 0.0190 | 184.1400 |
| domain_sft_v2_120 | conditional | 1 | 772 | 27 | 10 | 1 | 0.5311 | 0.0150 | 115.5750 |
| domain_sft_v2_120 | conditional | 2 | 707 | 43 | 5 | 0 | 0.4823 | 0.0142 | 141.7990 |
| domain_sft_v2_120 | conditional | 3 | 762 | 17 | 4 | 0 | 0.4751 | 0.0180 | 57.9934 |
| domain_sft_v2_120 | conditional | 4 | 785 | 28 | 2 | 0 | 0.4943 | 0.0145 | 78.2511 |
| domain_sft_v2_120 | unconditional | 0 | 778 | 0 | 0 | 4 | 0.4666 | 0.0219 | -40.7625 |
| domain_sft_v2_120 | unconditional | 1 | 731 | 0 | 0 | 14 | 0.4282 | 0.0177 | -98.8873 |
| domain_sft_v2_120 | unconditional | 2 | 693 | 0 | 0 | 2 | 0.3838 | 0.0234 | -25.0908 |
| domain_sft_v2_120 | unconditional | 3 | 792 | 6 | 2 | 0 | 0.4747 | 0.0173 | 13.0310 |
| domain_sft_v2_120 | unconditional | 4 | 810 | 5 | 1 | 0 | 0.4259 | 0.0178 | 6.2116 |
| domain_sft_v2_240 | conditional | 0 | 714 | 32 | 11 | 0 | 0.4510 | 0.0165 | 146.1286 |
| domain_sft_v2_240 | conditional | 1 | 769 | 54 | 23 | 1 | 0.5150 | 0.0159 | 275.2701 |
| domain_sft_v2_240 | conditional | 2 | 734 | 52 | 5 | 0 | 0.4305 | 0.0138 | 171.1427 |
| domain_sft_v2_240 | conditional | 3 | 763 | 26 | 6 | 1 | 0.4666 | 0.0174 | 91.3935 |
| domain_sft_v2_240 | conditional | 4 | 775 | 23 | 3 | 1 | 0.4852 | 0.0156 | 63.6219 |
| domain_sft_v2_240 | unconditional | 0 | 724 | 0 | 0 | 2 | 0.4296 | 0.0208 | -27.0591 |
| domain_sft_v2_240 | unconditional | 1 | 712 | 0 | 0 | 10 | 0.3778 | 0.0194 | -72.6817 |
| domain_sft_v2_240 | unconditional | 2 | 692 | 1 | 0 | 0 | 0.3931 | 0.0245 | -10.5471 |
| domain_sft_v2_240 | unconditional | 3 | 802 | 16 | 2 | 0 | 0.4738 | 0.0158 | 43.1261 |
| domain_sft_v2_240 | unconditional | 4 | 777 | 3 | 1 | 0 | 0.3810 | 0.0200 | 2.1576 |

## 5. Interpretation

This stage should be interpreted together with the previous training-step ablation.

- If a checkpoint has low held-out loss but unstable generation across seeds, it should not be selected only by loss.
- If a checkpoint has slightly higher loss but more stable conditional outputs, it may be better for demonstration and reward-guided generation.
- Conditional generation is expected to have higher topic relevance than unconditional generation.
- Reward-guided generation should be applied after this stage to the more stable checkpoint.

## 6. Next Recommended Step

Use the better checkpoint from this seed-robustness analysis as the base model for a larger reward-guided generation experiment.

Recommended next stage:

- increase reward-guided candidates from 8 to 32 or 64
- compare reward-selected outputs against ordinary conditional outputs
- keep both quantitative diagnostics and qualitative text previews

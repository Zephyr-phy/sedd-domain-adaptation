# Stage 17: DPO-proxy Checkpoint Evaluation Report

Generated at: `2026-07-07T00:54:57`

## 1. Goal

This stage evaluates whether the Stage 16B DPO-style preference-contrastive proxy checkpoint remains useful after preference training.

It checks whether preference training improves the selected examples without damaging held-out score-entropy loss or generation quality.

## 2. Held-out Loss

| model | mean loss | min loss | max loss | repeats |
|---|---:|---:|---:|---:|
| domain_sft_v2_240 | 244.2871 | 2.4185 | 771.7869 | 80 |
| stage16_dpo_proxy_from_240 | 234.6056 | 0.0000 | 803.2037 | 80 |

Relative held-out loss change from domain-SFT-240 to Stage 16B: `-3.96%`.

## 3. Generation Diagnostics

| model / mode | n | mean score | domain hits | target hits | off-topic hits | repetition | symbol ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| domain_sft_v2_240:conditional | 5 | 161.0278 | 37.4000 | 11.8000 | 0.6000 | 0.4655 | 0.1914 |
| domain_sft_v2_240:unconditional | 5 | -85.0993 | 4.0000 | 0.0000 | 2.2000 | 0.4053 | 0.2015 |
| stage16_dpo_proxy_from_240:conditional | 5 | 140.5199 | 36.6000 | 9.2000 | 0.2000 | 0.4750 | 0.1943 |
| stage16_dpo_proxy_from_240:unconditional | 5 | -82.6333 | 3.8000 | 0.4000 | 2.2000 | 0.4039 | 0.2016 |

## 4. Top Generated Samples

### 1. domain_sft_v2_240 / conditional / seed None

- score: `324.4153`
- domain hits: `54`
- target hits: `25`
- off-topic hits: `1`
- repetition: `0.5070`

```text
Score entropy is related to h L time , for outcome through i/dt. The phase m, the context of variance invalidity, occurs when the duration of the event is slowed and on averages, linearly on averages, r is also, a better control that predicts that the behavior is distributing towards the next events. Logistical analyses Large percentage number of noise parameters change on measurement time Finally, consolidation momentum in sufficient volume for noise level. To evaluate the power of a distribution at time 0 data gain s curves one of the stability variations by which noise based on a partition function predicts more loss in meaningful noise. That’s why the fitfitting control estimation Fig. 2c emerged after Wilf� Kallz and (25) non nonsignificant spiking statistics. Nonlinear change can imp
```

### 2. domain_sft_v2_240 / conditional / seed None

- score: `225.9450`
- domain hits: `52`
- target hits: `11`
- off-topic hits: `0`
- repetition: `0.4208`

```text
Score entropy is estimated as a single entropy of a coordinate-space. Pearson links-the factor intervals are sampled by the-lando torus recovers and descent function. pert. time is interpreted to produce the corresponding index (i.e. time) and agents (which are coimated in a coordinate space , i.borious. 25) intersection range, and gives coordinate an arbitrary depending on where the environment is. They depends on the joint coefficient of available inputs at pert. time, i.e.c. the data [28], i.e. 31]. Thus, in summary, the model model fit with the predictions of the content modality to late extent they retain all two-space variables to model data using. An excellent interpretation from Defer was cyclical hopping (Deck and Bartlett Kopp 1999). Our worldwide smooth discussed model solved wi
```

### 3. stage16_dpo_proxy_from_240 / conditional / seed None

- score: `205.1957`
- domain hits: `40`
- target hits: `15`
- off-topic hits: `0`
- repetition: `0.4641`

```text
Score entropy is good for maximum resolution, i.e. the combination of sparse and sparse modules or best shrinkregression algorithm can achieve a feature sampling. But impaired detection constraints are considered optimal detectings. 1 Bay. 1 model You will find from the main conditioning objective that the component-stimulus (ECFC) is too large in the overall signalogeneous(r) distribution function to maintain a useful diffusion model.Our version does suppression information rest the predincrad EEG spreadsheet to partially increase the precision. In, FIRBiotropy lowered to adds the triithmic signal dioxide to keep the maximum Alice balance 1 model with information Discussion. The properties of the algorithm are described. Network model A is a spatial matrix in the output space, for one of 
```

### 4. stage16_dpo_proxy_from_240 / conditional / seed None

- score: `186.3259`
- domain hits: `51`
- target hits: `7`
- off-topic hits: `0`
- repetition: `0.4510`

```text
Score entropy is estimated as a single entropy of a coordinate-space. Pearson links-normalized states are sampled by the-lando torus recovers and equilibrium p. pert. time is interpreted to be the corresponding index (i.e. time) of data states that are coimated within a coordinate space [p.borious. 25]. The range of quantities can be reduced based on which representations these stop. The dependence on each player entropy are available includes the pert. time dependence of the pert.c. time dependence [28, i.e. 31]. Thus, in many neurons the behavior of v with the pert. implies added modality to the constant output of all two-space variables to local spatial dependence. An earlier interpretation from D is the cyclical approach (Ick, Bartlett K., 1999; the RP smooth discussed here) with which
```

### 5. stage16_dpo_proxy_from_240 / conditional / seed None

- score: `166.6248`
- domain hits: `39`
- target hits: `13`
- off-topic hits: `1`
- repetition: `0.4987`

```text
Score entropy is related to h over time. This outcome, i/dt , of v m in the context of variance linearity, occurs where the fixally-normalized event and its averages flat linearly on averages, r is also, The better M function predicts that the behavior is distributing through the Progressive events model of QtLogos. Large percentage number of fair parameters change on measurement time Finally we check momentum in sampling volume for noise level. To evaluate the power of a distribution at time 0 data gain s curves one of the parameters of , which is based on a 500% or more loss in each session. That’s observed using experimentally posterior estimation Fig. 2 generates log 0.f� K (⁾ cross agents) with nonsignificant spiking statistics. Non multimodal prediction gain covariate for biases. fri
```

### 6. domain_sft_v2_240 / conditional / seed None

- score: `142.8711`
- domain hits: `32`
- target hits: `11`
- off-topic hits: `0`
- repetition: `0.4492`

```text
Score entropy is good for maximum resolution, i.e. the effort to a jade modules or best shrinkregression algorithm can achieve a feature those subtimesample, constraints are good e.g. Bay Bay. You should find and translate the GaussianVariance component to optimize the optimization of its unique probability functions. Also its overall probability scatter(r) distribution function should maintain a useful coupling between polarization angles. Noise suppression information minimize the maximum Khradiological signature partially increase Leader Poisson, whileBiotropy needs to adds Gaussian distribution vector strengths, and keep the maximum Alice values{ Geographical information Entropy The notion of conspiracy is quite useful. EntropyLow is a spatial matrix in the Hilbert space computation fo
```

## 5. Interpretation

Stage 16B should be accepted only if it keeps held-out loss reasonably stable and does not reduce conditional generation quality.

If the held-out loss becomes much worse, or if generated text becomes more repetitive or off-topic, the safer checkpoint remains `domain_sft_v2_240`.

If Stage 16B keeps held-out loss close to the previous checkpoint and improves conditional diagnostic scores, it can be used as the next base model for expanded reward-guided generation or a stronger preference-training stage.

## 6. Rollback

This stage does not overwrite earlier checkpoints.

Safe previous checkpoint:

```text
~/SEDD-TakeHome/outputs/domain_sft_v2_steps240/hf_model
```

Stage 16B checkpoint:

```text
~/SEDD-TakeHome/outputs/stage16_dpo_proxy/from_240/hf_model
```
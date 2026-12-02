# Stage 16A: DPO-style Preference Proxy Preflight

Generated at: `2026-07-06T19:12:21`

## Goal

This stage checks whether the current SEDD codebase exposes enough training/loss utilities to implement a DPO-style or preference-contrastive proxy objective.

It does **not** update model weights.

## Why this preflight is needed

Standard DPO assumes an autoregressive language model with sequence log-probabilities. SEDD is a discrete diffusion model, so we need to identify how the current implementation computes score-entropy loss before writing a safe pairwise objective.

## Files inspected

### mini_sft.py
- exists: `True`
- path: `/home/asus/SEDD-TakeHome/external/Score-Entropy-Discrete-Diffusion/mini_sft.py`
- functions:
  - line 12: `build_tiny_sft_texts`
  - line 66: `encode_fixed_length`
  - line 84: `main`
- selected loss/training mentions:
  - line 9: `import losses`
  - line 117: `loss_fn = losses.get_loss_fn(noise, graph, train=True)`
  - line 118: `optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)`
  - line 126: `optimizer.zero_grad(set_to_none=True)`
  - line 128: `loss = loss_fn(model, batch).mean()`
  - line 130: `if not torch.isfinite(loss):`
  - line 131: `raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")`
  - line 133: `loss.backward()`
  - line 135: `optimizer.step()`
  - line 139: `"loss": float(loss.detach().cpu()),`

### domain_sft_v2_ablation.py
- exists: `True`
- path: `/home/asus/SEDD-TakeHome/external/Score-Entropy-Discrete-Diffusion/domain_sft_v2_ablation.py`
- functions:
  - line 13: `build_domain_sft_texts`
  - line 51: `encode_fixed_length`
  - line 63: `save_model`
  - line 83: `main`
- selected loss/training mentions:
  - line 10: `import losses`
  - line 20: `"The SEDD model combines a transformer score network with a discrete noising graph and a score entropy loss.",`
  - line 24: `"A lower evaluation loss on held out domain prompts suggests that the fine tuned model better matches the target technical distribution.",`
  - line 25: `"Generation quality cannot be judged by loss alone, because fluent text may still drift away from the intended discrete diffusion topic.",`
  - line 30: `"The model may overfit when the dataset is small and the training loss decreases without a clear improvement in generation coherence.",`
  - line 31: `"A useful evaluation includes mean score entropy loss, minimum loss, maximum loss, domain keyword hits, repetition ratio, and symbol ratio.",`
  - line 41: `"A good interview explanation should emphasize the engineering pipeline, the rollback design, and the reason why loss and generation metrics differ.",`
  - line 45: `"Longer SFT runs should be evaluated carefully because lower loss may not always imply better semantic coherence.",`
  - line 125: `optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)`
  - line 126: `loss_fn = losses.get_loss_fn(noise, graph, train=True)`
  - line 134: `optimizer.zero_grad(set_to_none=True)`
  - line 135: `loss = loss_fn(model, batch)`

### eval_sft_loss.py
- exists: `True`
- path: `/home/asus/SEDD-TakeHome/external/Score-Entropy-Discrete-Diffusion/eval_sft_loss.py`
- functions:
  - line 13: `main`
- selected loss/training mentions:
  - line 9: `import losses`
  - line 14: `parser = argparse.ArgumentParser(description="Evaluate average SEDD loss on tiny SFT data")`
  - line 36: `loss_fn = losses.get_loss_fn(noise, graph, train=False)`
  - line 43: `loss = loss_fn(model, batch).mean()`
  - line 44: `values.append(float(loss.detach().cpu()))`
  - line 51: `"mean_loss": sum(values) / len(values),`
  - line 52: `"min_loss": min(values),`
  - line 53: `"max_loss": max(values),`
  - line 54: `"loss_values": values,`

### load_model.py
- exists: `True`
- path: `/home/asus/SEDD-TakeHome/external/Score-Entropy-Discrete-Diffusion/load_model.py`
- functions:
  - line 11: `load_model_hf`
  - line 18: `load_model_local`
  - line 36: `load_model`

### losses.py
- exists: `True`
- path: `/home/asus/SEDD-TakeHome/external/Score-Entropy-Discrete-Diffusion/losses.py`
- functions:
  - line 9: `get_loss_fn`
  - line 11: `loss_fn`
  - line 38: `get_optimizer`
  - line 52: `optimization_manager`
  - line 55: `optimize_fn`
  - line 77: `get_step_fn`
  - line 83: `step_fn`
- selected loss/training mentions:
  - line 9: `def get_loss_fn(noise, graph, train, sampling_eps=1e-3, lv=False):`
  - line 11: `def loss_fn(model, batch, cond=None, t=None, perturbed_batch=None):`
  - line 29: `loss = graph.score_entropy(log_score, sigma[:, None], perturbed_batch, batch)`
  - line 31: `loss = (dsigma[:, None] * loss).sum(dim=-1)`
  - line 33: `return loss`
  - line 35: `return loss_fn`
  - line 38: `def get_optimizer(config, params):`
  - line 39: `if config.optim.optimizer == 'Adam':`
  - line 40: `optimizer = optim.Adam(params, lr=config.optim.lr, betas=(config.optim.beta1, config.optim.beta2), eps=config.optim.eps,`
  - line 42: `elif config.optim.optimizer == 'AdamW':`
  - line 43: `optimizer = optim.AdamW(params, lr=config.optim.lr, betas=(config.optim.beta1, config.optim.beta2), eps=config.optim.eps,`
  - line 47: `f'Optimizer {config.optim.optimizer} not supported yet!')`

### utils.py
- exists: `True`
- path: `/home/asus/SEDD-TakeHome/external/Score-Entropy-Discrete-Diffusion/model/utils.py`
- functions:
  - line 5: `get_model_fn`
  - line 17: `model_fn`
  - line 39: `get_score_fn`
  - line 45: `score_fn`
- selected loss/training mentions:
  - line 33: `# otherwise output the raw values (we handle mlm training in losses.py)`

### transformer.py
- exists: `True`
- path: `/home/asus/SEDD-TakeHome/external/Score-Entropy-Discrete-Diffusion/model/transformer.py`
- functions:
  - line 13: `flash_attn_varlen_qkvpacked_func`
  - line 45: `modulate`
  - line 54: `__init__`
  - line 58: `forward`
  - line 64: `residual_linear`
  - line 83: `__init__`
  - line 94: `timestep_embedding`
  - line 114: `forward`
  - line 124: `__init__`
  - line 131: `forward`
  - line 143: `__init__`
  - line 168: `_get_bias_dropout_scale`
  - line 176: `forward`
  - line 217: `__init__`
  - line 226: `forward`
  - line 231: `__init__`
  - line 243: `forward`
  - line 251: `__init__`
  - line 275: `_get_bias_dropout_scale`
  - line 283: `forward`

## Next decision

If the existing scripts expose a reusable per-batch score-entropy loss, Stage 16B should implement a pairwise preference objective:

```text
total_loss = chosen_loss + alpha * max(0, margin - (rejected_loss - chosen_loss))
```

If the loss is too deeply embedded in the training scripts, Stage 16B should first refactor the loss calculation into a reusable helper before attempting preference optimization.

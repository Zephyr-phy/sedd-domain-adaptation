# Reproduction guide

## Environment

The recovered scripts were written for Linux/WSL with a CUDA-capable PyTorch environment, Hugging Face `transformers`, and the [official SEDD implementation](https://github.com/louaaron/Score-Entropy-Discrete-Diffusion). They import `load_model` and `losses` from that upstream checkout. The exact original upstream commit and complete dependency lockfile were not included in the submission ZIP. Follow upstream environment instructions and record the checkout commit before rerunning.

The stage-analysis scripts also use `Path.home() / "SEDD-TakeHome"` for their output tree. For an unchanged run, place an upstream checkout under `~/SEDD-TakeHome/external/Score-Entropy-Discrete-Diffusion` and expose that checkout on `PYTHONPATH`. Work on a copy of the repo if changing paths. The recovered metrics contain absolute paths from the original machine as historical provenance, not live references on another machine.

## Minimal training entry point

After installing the upstream environment and downloading the pretrained `louaaron/sedd-small` checkpoint, a new supervised run can be started with:

```bash
export PYTHONPATH="$PWD/src:$HOME/SEDD-TakeHome/external/Score-Entropy-Discrete-Diffusion"
python src/domain_sft_v2_ablation.py --base_model louaaron/sedd-small --steps 240 --out_dir "$HOME/SEDD-TakeHome/outputs/domain_sft_v2_steps240"
```

This command is derived from the recovered script arguments. It has **not** been executed in the current Windows environment. Reproducing the historical numerical values additionally requires matching the original software versions, seeds, evaluation inputs, and model artefacts.

## What is missing

- Saved model weights/checkpoints were excluded from the HR ZIP.
- Stage 11 preference-pair generation and Stage 14 preference-model evaluation driver scripts are absent.
- Full raw candidate/output trees and some intermediary preference data are absent.
- The original upstream checkout commit and an exact environment lockfile were not captured in the ZIP.

The included JSON/JSONL and reports let readers inspect reported outputs; they do not by themselves regenerate the complete pipeline. Do not treat the example command as verification of the historical result.

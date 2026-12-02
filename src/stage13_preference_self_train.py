import json
import random
import shutil
import statistics
from pathlib import Path
from datetime import datetime

import torch
from transformers import GPT2TokenizerFast

from load_model import load_model
import losses
from mini_sft import encode_fixed_length, build_tiny_sft_texts


ROOT = Path.home() / "SEDD-TakeHome"
OUT = ROOT / "outputs"

STAGE12 = OUT / "stage12_preference_filter"
STAGE13 = OUT / "stage13_preference_self_train"

DATA = STAGE13 / "data"
METRICS = STAGE13 / "metrics"
REPORTS = STAGE13 / "reports"
MODELS = STAGE13 / "models"

for p in [DATA, METRICS, REPORTS, MODELS]:
    p.mkdir(parents=True, exist_ok=True)

CHOSEN_TEXTS_PATH = STAGE12 / "data" / "chosen_texts.txt"

if not CHOSEN_TEXTS_PATH.exists():
    raise FileNotFoundError(f"Missing chosen texts: {CHOSEN_TEXTS_PATH}")

BASE_MODELS = {
    "from_120": OUT / "domain_sft_v2" / "hf_model",
    "from_240": OUT / "domain_sft_v2_steps240" / "hf_model",
}

SEQ_LEN = 128
BATCH_SIZE = 1
TRAIN_STEPS = 60
LR = 2e-6
SEED = 1313


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_chosen_texts(path):
    raw = path.read_text(encoding="utf-8", errors="ignore")
    texts = [x.strip() for x in raw.split("\n\n---\n\n") if x.strip()]
    return texts


def summarize(values):
    values = [float(v) for v in values]
    if not values:
        return {}
    values_sorted = sorted(values)
    n = len(values_sorted)

    def pct(p):
        idx = int(round((n - 1) * p))
        return values_sorted[idx]

    return {
        "n": n,
        "mean": sum(values_sorted) / n,
        "median": statistics.median(values_sorted),
        "std": statistics.pstdev(values_sorted) if n > 1 else 0.0,
        "min": min(values_sorted),
        "max": max(values_sorted),
        "p10": pct(0.10),
        "p90": pct(0.90),
    }


def eval_loss(model, graph, noise, input_ids, device):
    model.eval()
    loss_fn = losses.get_loss_fn(noise, graph, train=False)
    values = []

    with torch.no_grad():
        for i in range(input_ids.shape[0]):
            batch = input_ids[i:i+1].to(device)
            loss = loss_fn(model, batch)
            values.append(float(loss.detach().cpu().item()))

    return summarize(values)


def train_one(base_name, base_path, tokenizer, chosen_input_ids, heldout_input_ids, device):
    if not base_path.exists():
        raise FileNotFoundError(f"Missing base model path: {base_path}")

    out_dir = MODELS / f"preference_sft_{base_name}"
    hf_out = out_dir / "hf_model"

    if out_dir.exists():
        backup = STAGE13 / "rollback" / f"{out_dir.name}_old_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(out_dir), str(backup))

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n===== Training preference_sft_{base_name} =====")
    print(f"Base model: {base_path}")
    print(f"Output dir: {out_dir}")

    model, graph, noise = load_model(str(base_path), device)
    model.train()

    before_pref = eval_loss(model, graph, noise, chosen_input_ids, device)
    before_heldout = eval_loss(model, graph, noise, heldout_input_ids, device)

    train_loss_fn = losses.get_loss_fn(noise, graph, train=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    losses_over_time = []

    n = chosen_input_ids.shape[0]

    for step in range(1, TRAIN_STEPS + 1):
        idx = torch.randint(0, n, (BATCH_SIZE,))
        batch = chosen_input_ids[idx].to(device)

        optimizer.zero_grad(set_to_none=True)
        loss = train_loss_fn(model, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        loss_value = float(loss.detach().cpu().item())
        losses_over_time.append(loss_value)

        if step == 1 or step % 10 == 0 or step == TRAIN_STEPS:
            print({
                "step": step,
                "loss": loss_value,
                "lr": LR,
                "base": base_name,
            })

    after_pref = eval_loss(model, graph, noise, chosen_input_ids, device)
    after_heldout = eval_loss(model, graph, noise, heldout_input_ids, device)

    hf_out.mkdir(parents=True, exist_ok=True)

    if hasattr(model, "save_pretrained"):
        model.save_pretrained(str(hf_out))
        tokenizer.save_pretrained(str(hf_out))
    else:
        torch.save(model.state_dict(), out_dir / "preference_sft_state_dict.pt")
        if base_path.is_dir():
            shutil.copytree(base_path, hf_out, dirs_exist_ok=True)

    tokenizer.save_pretrained(str(out_dir / "tokenizer"))

    train_log = {
        "base_name": base_name,
        "base_path": str(base_path),
        "out_dir": str(out_dir),
        "hf_model": str(hf_out),
        "train_steps": TRAIN_STEPS,
        "lr": LR,
        "seq_len": SEQ_LEN,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "training_loss_values": losses_over_time,
        "training_loss_summary": summarize(losses_over_time),
        "before_preference_loss": before_pref,
        "after_preference_loss": after_pref,
        "before_heldout_loss": before_heldout,
        "after_heldout_loss": after_heldout,
    }

    (out_dir / "train_log.json").write_text(
        json.dumps(train_log, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    (out_dir / "README.md").write_text(
        f"""# Stage 13 Preference Self-Training: {base_name}

## Base model

`{base_path}`

## Output model

`{hf_out}`

## Training setup

- train steps: `{TRAIN_STEPS}`
- learning rate: `{LR}`
- sequence length: `{SEQ_LEN}`
- batch size: `{BATCH_SIZE}`
- seed: `{SEED}`

## Purpose

This checkpoint is trained on Stage 12 chosen-only preference texts.

It is not a full RL model. It is a lightweight preference self-training checkpoint.
""",
        encoding="utf-8"
    )

    return train_log


def main():
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    chosen_texts = load_chosen_texts(CHOSEN_TEXTS_PATH)
    if len(chosen_texts) == 0:
        raise ValueError("No chosen texts found.")

    # Save exact training corpus for reproducibility.
    corpus_path = DATA / "stage13_chosen_only_corpus.txt"
    corpus_path.write_text("\n\n---\n\n".join(chosen_texts), encoding="utf-8")

    heldout_texts = build_tiny_sft_texts()

    chosen_input_ids = encode_fixed_length(tokenizer, chosen_texts, SEQ_LEN)
    heldout_input_ids = encode_fixed_length(tokenizer, heldout_texts, SEQ_LEN)

    print("chosen texts:", len(chosen_texts))
    print("heldout texts:", len(heldout_texts))
    print("seq len:", SEQ_LEN)

    results = {}
    for base_name, base_path in BASE_MODELS.items():
        results[base_name] = train_one(
            base_name=base_name,
            base_path=base_path,
            tokenizer=tokenizer,
            chosen_input_ids=chosen_input_ids,
            heldout_input_ids=heldout_input_ids,
            device=device,
        )

    metrics = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "stage": "stage13_preference_self_train",
        "chosen_texts_path": str(CHOSEN_TEXTS_PATH),
        "chosen_text_count": len(chosen_texts),
        "heldout_text_count": len(heldout_texts),
        "train_steps": TRAIN_STEPS,
        "lr": LR,
        "seq_len": SEQ_LEN,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "results": results,
    }

    metrics_path = METRICS / "stage13_preference_self_train_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    report = []
    report.append("# Stage 13: Chosen-Only Preference Self-Training Report\n")
    report.append(f"Generated at: `{metrics['generated_at']}`\n")

    report.append("## 1. Goal\n")
    report.append(
        "This stage performs a lightweight preference self-training experiment. "
        "It uses the filtered chosen texts from Stage 12 as positive examples and fine-tunes two candidate base checkpoints separately.\n"
    )

    report.append("## 2. Compared Starting Checkpoints\n")
    for name, path in BASE_MODELS.items():
        report.append(f"- `{name}`: `{path}`")

    report.append("\n## 3. Training Setup\n")
    report.append(f"- chosen texts: `{len(chosen_texts)}`")
    report.append(f"- held-out evaluation texts: `{len(heldout_texts)}`")
    report.append(f"- train steps: `{TRAIN_STEPS}`")
    report.append(f"- learning rate: `{LR}`")
    report.append(f"- sequence length: `{SEQ_LEN}`")
    report.append(f"- batch size: `{BATCH_SIZE}`")
    report.append(f"- seed: `{SEED}`\n")

    report.append("## 4. Loss Comparison\n")
    report.append("| model | preference loss before | preference loss after | heldout loss before | heldout loss after |")
    report.append("|---|---:|---:|---:|---:|")

    for name, r in results.items():
        report.append(
            f"| `{name}` | "
            f"{r['before_preference_loss']['mean']:.4f} | "
            f"{r['after_preference_loss']['mean']:.4f} | "
            f"{r['before_heldout_loss']['mean']:.4f} | "
            f"{r['after_heldout_loss']['mean']:.4f} |"
        )

    report.append("\n## 5. Interpretation\n")
    report.append(
        "If preference loss decreases while held-out loss remains similar or improves, the preference self-training step is useful. "
        "If preference loss decreases but held-out loss becomes much worse, the model is probably overfitting the small chosen-only corpus.\n"
    )

    report.append("## 6. Limitation\n")
    report.append(
        "This is not full reinforcement learning. It only trains on chosen examples produced by a handcrafted reward function. "
        "The preference supervision should therefore be treated as weak supervision rather than human preference ground truth.\n"
    )

    report.append("## 7. Recommended Next Step\n")
    report.append(
        "Generate conditional samples from both Stage 13 checkpoints and compare them against Stage 9/10 reward diagnostics. "
        "Only proceed to stronger RL-lite or DPO-style training if Stage 13 does not damage held-out loss too much.\n"
    )

    report.append("## 8. Rollback\n")
    report.append("This stage does not modify earlier checkpoints. To remove this stage, delete:\n")
    report.append(f"`{STAGE13}`\n")

    report_path = REPORTS / "stage13_preference_self_train_report.md"
    report_path.write_text("\n".join(report), encoding="utf-8")

    (STAGE13 / "README.md").write_text(
        f"""# Stage 13: Chosen-Only Preference Self-Training

## Purpose

This stage uses Stage 12 chosen-only texts for lightweight preference self-training.

## Input

`{CHOSEN_TEXTS_PATH}`

## Outputs

- `{MODELS / "preference_sft_from_120"}`
- `{MODELS / "preference_sft_from_240"}`
- `{metrics_path}`
- `{report_path}`

## Rollback

Delete:

`{STAGE13}`
""",
        encoding="utf-8"
    )

    (STAGE13 / "NOTES.md").write_text(
        f"""# Stage 13 Notes

## What was done

Two preference-SFT checkpoints were trained from:

- domain_sft_v2_120
- domain_sft_v2_240

Both used the same Stage 12 chosen-only corpus.

## Why this matters

This is a safer bridge between reward-guided candidate ranking and full RL. It tests whether selected high-reward samples can improve the model without directly using a complex RL objective.

## Important caution

The chosen texts come from a handcrafted reward function, not human annotation. Therefore, this stage should be treated as weak preference self-training.

## Generated at

{datetime.now().isoformat(timespec="seconds")}
""",
        encoding="utf-8"
    )

    print("\n===== Stage 13 complete =====")
    print(f"Stage folder: {STAGE13}")
    print(f"Metrics:      {metrics_path}")
    print(f"Report:       {report_path}")
    print("\n===== Report preview =====")
    print("\n".join(report[:90]))


if __name__ == "__main__":
    main()

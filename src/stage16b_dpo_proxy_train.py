import argparse
import json
import random
import shutil
import statistics
from pathlib import Path
from datetime import datetime

import torch
import torch.nn.functional as F
from transformers import GPT2TokenizerFast

import losses
from load_model import load_model

try:
    from domain_sft_v2_ablation import encode_fixed_length
except Exception as e:
    raise RuntimeError("Could not import encode_fixed_length from domain_sft_v2_ablation.py") from e


ROOT = Path.home() / "SEDD-TakeHome"
OUT_ROOT = ROOT / "outputs" / "stage16_dpo_proxy" / "from_240"
HF_OUT = OUT_ROOT / "hf_model"
REPORTS = OUT_ROOT / "reports"
METRICS = OUT_ROOT / "metrics"
DATA = OUT_ROOT / "data"

for p in [OUT_ROOT, HF_OUT, REPORTS, METRICS, DATA]:
    p.mkdir(parents=True, exist_ok=True)


def find_preference_file():
    candidates = [
        ROOT / "outputs" / "stage12_preference_filter" / "data" / "strong_preference_pairs_train.jsonl",
        ROOT / "outputs" / "stage12_preference_filter" / "data" / "preference_pairs_train.jsonl",
        ROOT / "outputs" / "stage12_preference_filter" / "data" / "filtered_preference_pairs_train.jsonl",
        ROOT / "outputs" / "stage11_preference_pairs" / "data" / "preference_pairs_train.jsonl",
    ]

    for path in candidates:
        if path.exists():
            return path

    # fallback: search broadly
    for folder in [
        ROOT / "outputs" / "stage12_preference_filter",
        ROOT / "outputs" / "stage11_preference_pairs",
    ]:
        if folder.exists():
            files = sorted(folder.rglob("*train*.jsonl"))
            if files:
                return files[0]

    raise FileNotFoundError(
        "Could not find preference pair training jsonl. "
        "Expected files under stage12_preference_filter or stage11_preference_pairs."
    )


def get_text(item, side):
    keys = [
        f"{side}_text",
        f"{side}_output",
        f"{side}_sample",
        f"{side}_preview",
        side,
    ]
    for k in keys:
        v = item.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()

    raise KeyError(f"Could not find {side} text in pair keys: {list(item.keys())}")


def load_pairs(path):
    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            try:
                chosen = get_text(obj, "chosen")
                rejected = get_text(obj, "rejected")
            except Exception:
                continue

            if len(chosen) < 30 or len(rejected) < 30:
                continue

            pairs.append({
                "chosen": chosen,
                "rejected": rejected,
                "chosen_model": obj.get("chosen_model"),
                "rejected_model": obj.get("rejected_model"),
                "chosen_score": obj.get("chosen_score"),
                "rejected_score": obj.get("rejected_score"),
                "margin": obj.get("score_margin"),
                "raw": obj,
            })

    if not pairs:
        raise RuntimeError(f"No usable preference pairs found in {path}")

    return pairs


def load_tokenizer(base_model):
    try:
        return GPT2TokenizerFast.from_pretrained(str(base_model))
    except Exception:
        return GPT2TokenizerFast.from_pretrained("gpt2")


def encode_text(tokenizer, text, seq_len, device):
    ids = encode_fixed_length(tokenizer, text, seq_len)

    # encode_fixed_length may return a list or a torch.Tensor.
    # The SEDD loss expects shape [batch, seq_len] and dtype long.
    if isinstance(ids, torch.Tensor):
        ids = ids.detach()
        if ids.ndim == 2:
            ids = ids[0]
        ids = ids.to(device=device, dtype=torch.long)
        return ids.unsqueeze(0)

    if isinstance(ids, dict):
        ids = ids.get("input_ids", ids.get("ids"))

    return torch.tensor([list(map(int, ids))], dtype=torch.long, device=device)



def save_model_safely(model, tokenizer, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    saved = False

    # Most HF-style models
    try:
        if hasattr(model, "save_pretrained"):
            model.save_pretrained(str(output_dir))
            saved = True
    except Exception:
        pass

    # If model is wrapped
    try:
        if not saved and hasattr(model, "module") and hasattr(model.module, "save_pretrained"):
            model.module.save_pretrained(str(output_dir))
            saved = True
    except Exception:
        pass

    # Fallback
    if not saved:
        torch.save(model.state_dict(), output_dir / "stage16b_model_state_dict.pt")

    try:
        tokenizer.save_pretrained(str(output_dir))
    except Exception:
        pass

    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base_model",
        type=str,
        default=str(ROOT / "outputs" / "domain_sft_v2_steps240" / "hf_model"),
    )
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--beta", type=float, default=0.15)
    parser.add_argument("--margin", type=float, default=20.0)
    parser.add_argument("--temperature", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=1616)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    base_model = Path(args.base_model).expanduser()
    if not base_model.exists():
        fallback = ROOT / "outputs" / "domain_sft_v2" / "hf_model"
        if fallback.exists():
            print(f"[warn] base model not found: {base_model}")
            print(f"[warn] using fallback: {fallback}")
            base_model = fallback
        else:
            raise FileNotFoundError(f"Base model not found: {base_model}")

    pref_file = find_preference_file()
    pairs = load_pairs(pref_file)

    # Save exact training data copy for reproducibility
    shutil.copy2(pref_file, DATA / "preference_pairs_used.jsonl")

    print("device:", device)
    print("base_model:", base_model)
    print("preference_file:", pref_file)
    print("usable_pairs:", len(pairs))
    print("steps:", args.steps)
    print("lr:", args.lr)
    print("beta:", args.beta)
    print("margin:", args.margin)
    print("temperature:", args.temperature)

    tokenizer = load_tokenizer(base_model)

    loaded = load_model(str(base_model), device)
    if isinstance(loaded, tuple):
        if len(loaded) == 3:
            model, graph, noise = loaded
        elif len(loaded) == 4:
            model, graph, noise, _extra = loaded
        else:
            raise RuntimeError(f"Unexpected load_model return length: {len(loaded)}")
    else:
        raise RuntimeError("load_model did not return expected tuple")

    model.train()

    loss_fn = losses.get_loss_fn(noise, graph, train=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    train_log = []
    before_items = []

    # quick before snapshot
    with torch.no_grad():
        for i, pair in enumerate(pairs[: min(8, len(pairs))]):
            chosen_batch = encode_text(tokenizer, pair["chosen"], args.seq_len, device)
            rejected_batch = encode_text(tokenizer, pair["rejected"], args.seq_len, device)
            chosen_loss = loss_fn(model, chosen_batch).mean().detach().cpu().item()
            rejected_loss = loss_fn(model, rejected_batch).mean().detach().cpu().item()
            before_items.append({
                "pair_index": i,
                "chosen_loss": chosen_loss,
                "rejected_loss": rejected_loss,
                "loss_gap_rejected_minus_chosen": rejected_loss - chosen_loss,
            })

    print("before_mean_chosen_loss:", statistics.mean(x["chosen_loss"] for x in before_items))
    print("before_mean_rejected_loss:", statistics.mean(x["rejected_loss"] for x in before_items))

    for step in range(1, args.steps + 1):
        pair = random.choice(pairs)

        chosen_batch = encode_text(tokenizer, pair["chosen"], args.seq_len, device)
        rejected_batch = encode_text(tokenizer, pair["rejected"], args.seq_len, device)

        chosen_loss = loss_fn(model, chosen_batch).mean()
        rejected_loss = loss_fn(model, rejected_batch).mean()

        # Preference proxy:
        # encourage chosen_loss < rejected_loss - margin
        raw_delta = chosen_loss - rejected_loss + args.margin
        clipped_delta = torch.clamp(raw_delta, min=-100.0, max=100.0)
        pairwise_loss = F.softplus(clipped_delta / args.temperature) * args.temperature

        total_loss = chosen_loss + args.beta * pairwise_loss

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        log_item = {
            "step": step,
            "total_loss": float(total_loss.detach().cpu()),
            "chosen_loss": float(chosen_loss.detach().cpu()),
            "rejected_loss": float(rejected_loss.detach().cpu()),
            "loss_gap_rejected_minus_chosen": float((rejected_loss - chosen_loss).detach().cpu()),
            "pairwise_loss": float(pairwise_loss.detach().cpu()),
            "chosen_model": pair.get("chosen_model"),
            "rejected_model": pair.get("rejected_model"),
            "chosen_score": pair.get("chosen_score"),
            "rejected_score": pair.get("rejected_score"),
            "score_margin": pair.get("margin"),
        }
        train_log.append(log_item)

        if step == 1 or step % 10 == 0 or step == args.steps:
            print(json.dumps(log_item, ensure_ascii=False))

    after_items = []
    model.eval()
    with torch.no_grad():
        for i, pair in enumerate(pairs[: min(8, len(pairs))]):
            chosen_batch = encode_text(tokenizer, pair["chosen"], args.seq_len, device)
            rejected_batch = encode_text(tokenizer, pair["rejected"], args.seq_len, device)
            chosen_loss = loss_fn(model, chosen_batch).mean().detach().cpu().item()
            rejected_loss = loss_fn(model, rejected_batch).mean().detach().cpu().item()
            after_items.append({
                "pair_index": i,
                "chosen_loss": chosen_loss,
                "rejected_loss": rejected_loss,
                "loss_gap_rejected_minus_chosen": rejected_loss - chosen_loss,
            })

    saved_hf = save_model_safely(model, tokenizer, HF_OUT)

    log_path = METRICS / "stage16b_train_log.jsonl"
    with open(log_path, "w", encoding="utf-8") as f:
        for item in train_log:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    summary = {
        "stage": "16B",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "base_model": str(base_model),
        "output_model": str(HF_OUT),
        "preference_file": str(pref_file),
        "usable_pairs": len(pairs),
        "steps": args.steps,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "beta": args.beta,
        "margin": args.margin,
        "temperature": args.temperature,
        "seed": args.seed,
        "before": {
            "mean_chosen_loss": statistics.mean(x["chosen_loss"] for x in before_items),
            "mean_rejected_loss": statistics.mean(x["rejected_loss"] for x in before_items),
            "mean_gap_rejected_minus_chosen": statistics.mean(x["loss_gap_rejected_minus_chosen"] for x in before_items),
            "items": before_items,
        },
        "after": {
            "mean_chosen_loss": statistics.mean(x["chosen_loss"] for x in after_items),
            "mean_rejected_loss": statistics.mean(x["rejected_loss"] for x in after_items),
            "mean_gap_rejected_minus_chosen": statistics.mean(x["loss_gap_rejected_minus_chosen"] for x in after_items),
            "items": after_items,
        },
        "saved_hf_style": saved_hf,
        "train_log": str(log_path),
    }

    summary_path = METRICS / "stage16b_dpo_proxy_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    md = []
    md.append("# Stage 16B: DPO-style Preference-Contrastive Proxy Training")
    md.append("")
    md.append(f"Generated at: `{summary['generated_at']}`")
    md.append("")
    md.append("## 1. Goal")
    md.append("")
    md.append("This stage performs a lightweight preference-based training step using reward-selected chosen/rejected pairs.")
    md.append("")
    md.append("It is not full PPO-style reinforcement learning. Instead, it adapts the idea of preference optimization to SEDD by using score-entropy loss as a proxy preference signal.")
    md.append("")
    md.append("## 2. Training Idea")
    md.append("")
    md.append("For each preference pair:")
    md.append("")
    md.append("- chosen text: selected by the reward function")
    md.append("- rejected text: lower-ranked alternative")
    md.append("")
    md.append("The model is trained so that:")
    md.append("")
    md.append("```text")
    md.append("chosen_loss < rejected_loss")
    md.append("```")
    md.append("")
    md.append("The implemented objective is:")
    md.append("")
    md.append("```text")
    md.append("total_loss = chosen_loss + beta * softplus((chosen_loss - rejected_loss + margin) / temperature) * temperature")
    md.append("```")
    md.append("")
    md.append("## 3. Setup")
    md.append("")
    md.append(f"- base model: `{summary['base_model']}`")
    md.append(f"- output model: `{summary['output_model']}`")
    md.append(f"- preference file: `{summary['preference_file']}`")
    md.append(f"- usable pairs: `{summary['usable_pairs']}`")
    md.append(f"- steps: `{summary['steps']}`")
    md.append(f"- learning rate: `{summary['lr']}`")
    md.append(f"- beta: `{summary['beta']}`")
    md.append(f"- margin: `{summary['margin']}`")
    md.append(f"- temperature: `{summary['temperature']}`")
    md.append(f"- seed: `{summary['seed']}`")
    md.append("")
    md.append("## 4. Before / After Snapshot")
    md.append("")
    md.append("| metric | before | after |")
    md.append("|---|---:|---:|")
    md.append(f"| mean chosen loss | {summary['before']['mean_chosen_loss']:.4f} | {summary['after']['mean_chosen_loss']:.4f} |")
    md.append(f"| mean rejected loss | {summary['before']['mean_rejected_loss']:.4f} | {summary['after']['mean_rejected_loss']:.4f} |")
    md.append(f"| mean gap rejected - chosen | {summary['before']['mean_gap_rejected_minus_chosen']:.4f} | {summary['after']['mean_gap_rejected_minus_chosen']:.4f} |")
    md.append("")
    md.append("## 5. Interpretation")
    md.append("")
    md.append("This stage should be considered useful if the chosen loss decreases and the rejected-minus-chosen gap becomes larger or remains positive, without causing obvious instability.")
    md.append("")
    md.append("However, because the preference labels come from a hand-designed reward function rather than human annotation, the result should be described as reward-filtered preference self-training, not as fully validated human-aligned RL.")
    md.append("")
    md.append("## 6. Limitation")
    md.append("")
    md.append("This stage does not estimate true denoising trajectory-level policy gradients. It only uses score-entropy loss as a practical proxy for preference optimization.")
    md.append("")
    md.append("## 7. Recommended Next Step")
    md.append("")
    md.append("Evaluate this checkpoint with held-out score-entropy loss and generation diagnostics. If the held-out loss or conditional generation quality becomes worse, roll back to domain_sft_v2_240.")
    md.append("")
    md.append("## 8. Rollback")
    md.append("")
    md.append("This stage saves a separate checkpoint and does not overwrite previous models. To remove it, delete:")
    md.append("")
    md.append("```text")
    md.append(str(OUT_ROOT))
    md.append("```")
    md.append("")

    report_path = REPORTS / "stage16b_dpo_proxy_report.md"
    report_path.write_text("\n".join(md), encoding="utf-8")

    notes = []
    notes.append("# Stage 16B Notes")
    notes.append("")
    notes.append("Stage 16B runs a DPO-style preference proxy objective.")
    notes.append("")
    notes.append("Important distinction:")
    notes.append("")
    notes.append("- Reward-guided generation only ranks outputs.")
    notes.append("- Stage 16B updates model weights using chosen/rejected preference pairs.")
    notes.append("- This is still not full RL because it does not optimize a full denoising trajectory policy.")
    notes.append("")
    notes.append("Main checkpoint remains:")
    notes.append("")
    notes.append("```text")
    notes.append(str(base_model))
    notes.append("```")
    notes.append("")
    notes.append("New experimental checkpoint:")
    notes.append("")
    notes.append("```text")
    notes.append(str(HF_OUT))
    notes.append("```")
    notes.append("")
    notes.append("Rollback:")
    notes.append("")
    notes.append("```text")
    notes.append(f"rm -rf {OUT_ROOT}")
    notes.append("```")
    notes.append("")

    notes_path = OUT_ROOT / "NOTES.md"
    notes_path.write_text("\n".join(notes), encoding="utf-8")

    readme = []
    readme.append("# Stage 16B Output")
    readme.append("")
    readme.append("This folder contains the DPO-style preference proxy experiment.")
    readme.append("")
    readme.append("## Important files")
    readme.append("")
    readme.append(f"- model checkpoint: `{HF_OUT}`")
    readme.append(f"- report: `{report_path}`")
    readme.append(f"- summary metrics: `{summary_path}`")
    readme.append(f"- training log: `{log_path}`")
    readme.append(f"- preference data copy: `{DATA / 'preference_pairs_used.jsonl'}`")
    readme.append(f"- notes: `{notes_path}`")
    readme.append("")
    readme.append("## Status")
    readme.append("")
    readme.append("This is an experimental preference-optimization checkpoint. It should be evaluated before being used as the final model.")
    readme.append("")

    readme_path = OUT_ROOT / "README.md"
    readme_path.write_text("\n".join(readme), encoding="utf-8")

    print("")
    print("===== Stage 16B finished =====")
    print("Model saved to:", HF_OUT)
    print("Summary JSON:", summary_path)
    print("Train log:", log_path)
    print("Report MD:", report_path)
    print("Notes MD:", notes_path)
    print("README:", readme_path)
    print("")
    print("===== Before / After =====")
    print("before mean chosen loss:", summary["before"]["mean_chosen_loss"])
    print("after  mean chosen loss:", summary["after"]["mean_chosen_loss"])
    print("before mean rejected loss:", summary["before"]["mean_rejected_loss"])
    print("after  mean rejected loss:", summary["after"]["mean_rejected_loss"])
    print("before gap rejected-chosen:", summary["before"]["mean_gap_rejected_minus_chosen"])
    print("after  gap rejected-chosen:", summary["after"]["mean_gap_rejected_minus_chosen"])
    print("")
    print("===== Report preview =====")
    print(report_path.read_text(encoding="utf-8")[:3000])


if __name__ == "__main__":
    main()

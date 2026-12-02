import json
import re
import statistics
from pathlib import Path
from datetime import datetime

ROOT = Path.home() / "SEDD-TakeHome"
STAGE17 = ROOT / "outputs" / "stage17_dpo_proxy_eval"
RAW = STAGE17 / "raw_samples"
METRICS = STAGE17 / "metrics"
REPORTS = STAGE17 / "reports"

DOMAIN_TERMS = [
    "score entropy", "score", "entropy", "discrete diffusion", "diffusion",
    "graph", "noise", "denoising", "sampling", "distribution",
    "likelihood", "gradient", "model"
]

TARGET_TERMS = [
    "score entropy",
    "discrete diffusion",
    "diffusion model",
    "noise",
    "denoising",
    "sampling"
]

OFF_TOPIC_TERMS = [
    "police", "facebook", "wedding", "football", "guardian",
    "lawyer", "murder", "shooting", "christmas", "election",
    "hotel", "portland", "qatar"
]

def load_json(path):
    if not path.exists():
        return {"missing": True}
    return json.loads(path.read_text(encoding="utf-8"))

def clean_text(text):
    lines = []
    bad_prefixes = (
        "warning:", "futurewarning", "loading", "device:", "hf_hub",
        "/home/", "traceback", "usage:", "[seed]"
    )
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.lower().startswith(bad_prefixes):
            continue
        if "FutureWarning" in s or "deprecated" in s:
            continue
        lines.append(s)
    return " ".join(lines)

def word_list(text):
    return re.findall(r"[A-Za-z][A-Za-z0-9_'-]*|\d+(?:\.\d+)?", text.lower())

def count_phrase(text, phrases):
    low = text.lower()
    return sum(low.count(p.lower()) for p in phrases)

def diagnose(path):
    raw = path.read_text(encoding="utf-8", errors="ignore")
    text = clean_text(raw)
    words = word_list(text)
    n_words = len(words)
    unique_words = len(set(words)) if words else 0

    domain_hits = count_phrase(text, DOMAIN_TERMS)
    target_hits = count_phrase(text, TARGET_TERMS)
    off_topic_hits = count_phrase(text, OFF_TOPIC_TERMS)

    repetition = 1 - unique_words / max(n_words, 1)
    symbol_ratio = len(re.findall(r"[^A-Za-z0-9\\s]", text)) / max(len(text), 1)

    diagnostic_score = (
        domain_hits * 4
        + target_hits * 8
        - off_topic_hits * 12
        - repetition * 60
        - symbol_ratio * 250
    )

    return {
        "file": str(path),
        "words": n_words,
        "domain_hits": domain_hits,
        "target_hits": target_hits,
        "off_topic_hits": off_topic_hits,
        "repetition": repetition,
        "symbol_ratio": symbol_ratio,
        "diagnostic_score": diagnostic_score,
        "preview": text[:800],
    }

def mean(xs):
    return sum(xs) / len(xs) if xs else None

loss_base = load_json(METRICS / "eval_domain_sft_v2_240.json")
loss_dpo = load_json(METRICS / "eval_stage16_dpo_proxy_from_240.json")

records = []
for path in sorted(RAW.glob("*.txt")):
    name = path.stem
    if name.startswith("domain_sft_v2_240"):
        model = "domain_sft_v2_240"
    elif name.startswith("stage16_dpo_proxy_from_240"):
        model = "stage16_dpo_proxy_from_240"
    else:
        model = "unknown"

    mode = "conditional" if "_conditional_" in name else "unconditional"
    seed_match = re.search(r"seed(\\d+)", name)
    seed = int(seed_match.group(1)) if seed_match else None

    d = diagnose(path)
    d.update({"model": model, "mode": mode, "seed": seed})
    records.append(d)

summary = {}
for model in sorted(set(r["model"] for r in records)):
    for mode in sorted(set(r["mode"] for r in records)):
        group = [r for r in records if r["model"] == model and r["mode"] == mode]
        if not group:
            continue
        summary[f"{model}:{mode}"] = {
            "n": len(group),
            "mean_score": mean([r["diagnostic_score"] for r in group]),
            "mean_domain_hits": mean([r["domain_hits"] for r in group]),
            "mean_target_hits": mean([r["target_hits"] for r in group]),
            "mean_off_topic_hits": mean([r["off_topic_hits"] for r in group]),
            "mean_repetition": mean([r["repetition"] for r in group]),
            "mean_symbol_ratio": mean([r["symbol_ratio"] for r in group]),
        }

result = {
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "loss": {
        "domain_sft_v2_240": loss_base,
        "stage16_dpo_proxy_from_240": loss_dpo,
    },
    "generation_summary": summary,
    "records": records,
}

(METRICS / "stage17_dpo_proxy_eval_metrics.json").write_text(
    json.dumps(result, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

def fmt(x):
    if x is None:
        return "NA"
    if isinstance(x, float):
        return f"{x:.4f}"
    return str(x)

base_loss = loss_base.get("mean_loss")
dpo_loss = loss_dpo.get("mean_loss")
loss_change = None
if isinstance(base_loss, (int, float)) and isinstance(dpo_loss, (int, float)):
    loss_change = (dpo_loss - base_loss) / base_loss * 100

lines = []
lines.append("# Stage 17: DPO-proxy Checkpoint Evaluation Report")
lines.append("")
lines.append(f"Generated at: `{result['generated_at']}`")
lines.append("")
lines.append("## 1. Goal")
lines.append("")
lines.append("This stage evaluates whether the Stage 16B DPO-style preference-contrastive proxy checkpoint remains useful after preference training.")
lines.append("")
lines.append("It checks whether preference training improves the selected examples without damaging held-out score-entropy loss or generation quality.")
lines.append("")
lines.append("## 2. Held-out Loss")
lines.append("")
lines.append("| model | mean loss | min loss | max loss | repeats |")
lines.append("|---|---:|---:|---:|---:|")
for name, data in [
    ("domain_sft_v2_240", loss_base),
    ("stage16_dpo_proxy_from_240", loss_dpo),
]:
    lines.append(
        f"| {name} | {fmt(data.get('mean_loss'))} | {fmt(data.get('min_loss'))} | {fmt(data.get('max_loss'))} | {fmt(data.get('repeats'))} |"
    )
lines.append("")
if loss_change is not None:
    lines.append(f"Relative held-out loss change from domain-SFT-240 to Stage 16B: `{loss_change:.2f}%`.")
    lines.append("")
lines.append("## 3. Generation Diagnostics")
lines.append("")
lines.append("| model / mode | n | mean score | domain hits | target hits | off-topic hits | repetition | symbol ratio |")
lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
for key, item in sorted(summary.items()):
    lines.append(
        f"| {key} | {item['n']} | {fmt(item['mean_score'])} | {fmt(item['mean_domain_hits'])} | {fmt(item['mean_target_hits'])} | {fmt(item['mean_off_topic_hits'])} | {fmt(item['mean_repetition'])} | {fmt(item['mean_symbol_ratio'])} |"
    )
lines.append("")
lines.append("## 4. Top Generated Samples")
lines.append("")
top = sorted(records, key=lambda x: x["diagnostic_score"], reverse=True)[:6]
for i, r in enumerate(top, 1):
    lines.append(f"### {i}. {r['model']} / {r['mode']} / seed {r['seed']}")
    lines.append("")
    lines.append(f"- score: `{r['diagnostic_score']:.4f}`")
    lines.append(f"- domain hits: `{r['domain_hits']}`")
    lines.append(f"- target hits: `{r['target_hits']}`")
    lines.append(f"- off-topic hits: `{r['off_topic_hits']}`")
    lines.append(f"- repetition: `{r['repetition']:.4f}`")
    lines.append("")
    lines.append("```text")
    lines.append(r["preview"])
    lines.append("```")
    lines.append("")
lines.append("## 5. Interpretation")
lines.append("")
lines.append("Stage 16B should be accepted only if it keeps held-out loss reasonably stable and does not reduce conditional generation quality.")
lines.append("")
lines.append("If the held-out loss becomes much worse, or if generated text becomes more repetitive or off-topic, the safer checkpoint remains `domain_sft_v2_240`.")
lines.append("")
lines.append("If Stage 16B keeps held-out loss close to the previous checkpoint and improves conditional diagnostic scores, it can be used as the next base model for expanded reward-guided generation or a stronger preference-training stage.")
lines.append("")
lines.append("## 6. Rollback")
lines.append("")
lines.append("This stage does not overwrite earlier checkpoints.")
lines.append("")
lines.append("Safe previous checkpoint:")
lines.append("")
lines.append("```text")
lines.append("~/SEDD-TakeHome/outputs/domain_sft_v2_steps240/hf_model")
lines.append("```")
lines.append("")
lines.append("Stage 16B checkpoint:")
lines.append("")
lines.append("```text")
lines.append("~/SEDD-TakeHome/outputs/stage16_dpo_proxy/from_240/hf_model")
lines.append("```")

report_path = REPORTS / "stage17_dpo_proxy_eval_report.md"
report_path.write_text("\n".join(lines), encoding="utf-8")

print("===== Stage 17 finished =====")
print("Metrics JSON:", METRICS / "stage17_dpo_proxy_eval_metrics.json")
print("Report MD:", report_path)
print("README:", STAGE17 / "README.md")
print("NOTES:", STAGE17 / "NOTES.md")
print("")
print("===== Report preview =====")
print("\n".join(lines[:120]))

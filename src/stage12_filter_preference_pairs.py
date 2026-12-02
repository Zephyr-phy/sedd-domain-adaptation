import json
import re
import statistics
from pathlib import Path
from datetime import datetime

ROOT = Path.home() / "SEDD-TakeHome"
OUT = ROOT / "outputs"

STAGE11 = OUT / "stage11_preference_pairs"
STAGE12 = OUT / "stage12_preference_filter"

DATA = STAGE12 / "data"
METRICS = STAGE12 / "metrics"
REPORTS = STAGE12 / "reports"

for p in [DATA, METRICS, REPORTS]:
    p.mkdir(parents=True, exist_ok=True)

SOURCE = STAGE11 / "data" / "preference_pairs.jsonl"

if not SOURCE.exists():
    raise FileNotFoundError(f"Missing Stage 11 preference file: {SOURCE}")

DOMAIN_TERMS = [
    "score entropy",
    "discrete diffusion",
    "diffusion",
    "entropy",
    "score",
    "noise",
    "denoising",
    "graph",
    "sampling",
    "distribution",
    "likelihood",
    "gradient",
    "model",
]

OFF_TOPIC_TERMS = [
    "police",
    "facebook",
    "wedding",
    "football",
    "guardian",
    "lawyer",
    "murder",
    "airport",
    "trump",
    "christmas",
    "california",
    "australia",
    "hotel",
    "gym",
]


def read_jsonl(path):
    rows = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def word_count(text):
    return len(re.findall(r"[A-Za-z]{2,}", text or ""))


def term_count(text, terms):
    lower = (text or "").lower()
    return sum(lower.count(t.lower()) for t in terms)


def repetition_ratio(text):
    tokens = re.findall(r"[A-Za-z]{2,}", (text or "").lower())
    if len(tokens) < 2:
        return 0.0
    return 1.0 - len(set(tokens)) / len(tokens)


def symbol_ratio(text):
    if not text:
        return 0.0
    return sum(1 for c in text if (not c.isalnum()) and (not c.isspace())) / len(text)


def enrich_pair(p):
    chosen = p.get("chosen", "")
    rejected = p.get("rejected", "")
    meta = p.get("metadata", {})

    p["chosen_words"] = word_count(chosen)
    p["rejected_words"] = word_count(rejected)

    p["chosen_domain_hits_auto"] = term_count(chosen, DOMAIN_TERMS)
    p["rejected_domain_hits_auto"] = term_count(rejected, DOMAIN_TERMS)

    p["chosen_off_topic_hits_auto"] = term_count(chosen, OFF_TOPIC_TERMS)
    p["rejected_off_topic_hits_auto"] = term_count(rejected, OFF_TOPIC_TERMS)

    p["chosen_repetition_auto"] = repetition_ratio(chosen)
    p["rejected_repetition_auto"] = repetition_ratio(rejected)

    p["chosen_symbol_auto"] = symbol_ratio(chosen)
    p["rejected_symbol_auto"] = symbol_ratio(rejected)

    p["is_cross_model"] = p.get("chosen_model") != p.get("rejected_model")

    p["is_clean_chosen"] = (
        p["chosen_words"] >= 40
        and p["chosen_domain_hits_auto"] >= 2
        and p["chosen_off_topic_hits_auto"] <= 1
        and p["chosen_repetition_auto"] <= 0.60
        and p["chosen_symbol_auto"] <= 0.08
    )

    p["is_strong_margin"] = float(p.get("score_margin", 0)) >= 120

    p["is_strong_pair"] = (
        p["is_strong_margin"]
        and p["is_clean_chosen"]
    )

    return p


def dedup_texts(texts):
    seen = set()
    out = []
    for t in texts:
        key = re.sub(r"\s+", " ", t.lower()).strip()[:500]
        if key in seen:
            continue
        seen.add(key)
        out.append(t)
    return out


pairs = [enrich_pair(p) for p in read_jsonl(SOURCE)]

strong_pairs = [p for p in pairs if p["is_strong_pair"]]
cross_model_pairs = [p for p in strong_pairs if p["is_cross_model"]]
same_model_pairs = [p for p in strong_pairs if not p["is_cross_model"]]

# 如果 clean 规则太严格导致数量太少，就用 margin 最大的 pair 作为 fallback。
if len(strong_pairs) < 16:
    strong_pairs = sorted(
        [p for p in pairs if float(p.get("score_margin", 0)) >= 80],
        key=lambda x: float(x.get("score_margin", 0)),
        reverse=True
    )[:48]
    cross_model_pairs = [p for p in strong_pairs if p["is_cross_model"]]
    same_model_pairs = [p for p in strong_pairs if not p["is_cross_model"]]

strong_pairs = sorted(strong_pairs, key=lambda x: float(x.get("score_margin", 0)), reverse=True)

train_cut = max(1, int(len(strong_pairs) * 0.9))
train_pairs = strong_pairs[:train_cut]
dev_pairs = strong_pairs[train_cut:]

chosen_texts = dedup_texts([p["chosen"] for p in strong_pairs])
rejected_texts = dedup_texts([p["rejected"] for p in strong_pairs])

paths = {
    "strong_pairs": DATA / "strong_preference_pairs.jsonl",
    "train_pairs": DATA / "strong_preference_pairs_train.jsonl",
    "dev_pairs": DATA / "strong_preference_pairs_dev.jsonl",
    "cross_model_pairs": DATA / "cross_model_preference_pairs.jsonl",
    "same_model_pairs": DATA / "same_model_preference_pairs.jsonl",
    "chosen_texts": DATA / "chosen_texts.txt",
    "rejected_texts": DATA / "rejected_texts.txt",
}

write_jsonl(paths["strong_pairs"], strong_pairs)
write_jsonl(paths["train_pairs"], train_pairs)
write_jsonl(paths["dev_pairs"], dev_pairs)
write_jsonl(paths["cross_model_pairs"], cross_model_pairs)
write_jsonl(paths["same_model_pairs"], same_model_pairs)

paths["chosen_texts"].write_text("\n\n---\n\n".join(chosen_texts), encoding="utf-8")
paths["rejected_texts"].write_text("\n\n---\n\n".join(rejected_texts), encoding="utf-8")

margins = [float(p.get("score_margin", 0)) for p in strong_pairs]
chosen_models = {}
for p in strong_pairs:
    m = p.get("chosen_model", "unknown")
    chosen_models[m] = chosen_models.get(m, 0) + 1

metrics = {
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "source": str(SOURCE),
    "total_stage11_pairs": len(pairs),
    "strong_pairs": len(strong_pairs),
    "train_pairs": len(train_pairs),
    "dev_pairs": len(dev_pairs),
    "cross_model_pairs": len(cross_model_pairs),
    "same_model_pairs": len(same_model_pairs),
    "chosen_texts": len(chosen_texts),
    "rejected_texts": len(rejected_texts),
    "chosen_model_counts": chosen_models,
    "score_margin": {
        "mean": statistics.mean(margins) if margins else None,
        "median": statistics.median(margins) if margins else None,
        "min": min(margins) if margins else None,
        "max": max(margins) if margins else None,
    },
    "paths": {k: str(v) for k, v in paths.items()},
}

metrics_path = METRICS / "stage12_preference_filter_metrics.json"
metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

report = []
report.append("# Stage 12: Preference Pair Filtering Report\n")
report.append(f"Generated at: `{metrics['generated_at']}`\n")

report.append("## 1. Goal\n")
report.append(
    "This stage filters Stage 11 preference pairs into a cleaner and stronger preference dataset. "
    "It does not modify model weights. The purpose is to prepare a safer input for later RL-lite or preference self-training.\n"
)

report.append("## 2. Summary\n")
report.append(f"- Stage 11 total pairs: `{len(pairs)}`")
report.append(f"- Strong pairs kept: `{len(strong_pairs)}`")
report.append(f"- Train pairs: `{len(train_pairs)}`")
report.append(f"- Dev pairs: `{len(dev_pairs)}`")
report.append(f"- Cross-model pairs: `{len(cross_model_pairs)}`")
report.append(f"- Same-model pairs: `{len(same_model_pairs)}`")
report.append(f"- Unique chosen texts: `{len(chosen_texts)}`")
report.append(f"- Unique rejected texts: `{len(rejected_texts)}`\n")

report.append("## 3. Chosen Model Counts\n")
for model, count in sorted(chosen_models.items(), key=lambda x: x[1], reverse=True):
    report.append(f"- `{model}`: `{count}`")

report.append("\n## 4. Score Margin Summary\n")
for k, v in metrics["score_margin"].items():
    report.append(f"- {k}: `{v}`")

report.append("\n## 5. Top Strong Preference Pairs\n")
report.append("| rank | chosen model | rejected model | margin | chosen words | rejected words | cross model |")
report.append("|---:|---|---|---:|---:|---:|---|")
for i, p in enumerate(strong_pairs[:12], start=1):
    report.append(
        f"| {i} | {p.get('chosen_model')} | {p.get('rejected_model')} | "
        f"{float(p.get('score_margin', 0)):.3f} | {p['chosen_words']} | {p['rejected_words']} | {p['is_cross_model']} |"
    )

report.append("\n## 6. Interpretation\n")
report.append(
    "The filtered dataset is more suitable for preference-based optimization than raw Stage 11 pairs. "
    "Same-model pairs are useful for teaching the model which samples are better under the same checkpoint. "
    "Cross-model pairs are useful for comparing checkpoints, but the final checkpoint choice should still combine held-out loss, seed robustness, reward ablation, and qualitative inspection.\n"
)

report.append("## 7. Limitation\n")
report.append(
    "These preference labels are still weak labels because they are generated from a handcrafted reward function. "
    "They should be used as lightweight preference supervision, not as human preference ground truth.\n"
)

report.append("## 8. Recommended Next Step\n")
report.append(
    "Use the strong chosen texts or strong chosen/rejected pairs for Stage 13. "
    "The safest next experiment is chosen-only preference self-training from both `domain_sft_v2_120` and `domain_sft_v2_240`, then compare held-out loss and generation diagnostics again.\n"
)

report.append("## 9. Rollback\n")
report.append("This stage does not modify previous checkpoints. To remove this stage, delete:\n")
report.append(f"`{STAGE12}`\n")

report_path = REPORTS / "stage12_preference_filter_report.md"
report_path.write_text("\n".join(report), encoding="utf-8")

readme = f"""# Stage 12: Preference Pair Filtering

## Purpose

This stage filters Stage 11 preference pairs into stronger and cleaner preference data.

It creates:

- strong preference pairs
- train/dev split
- cross-model pair subset
- same-model pair subset
- chosen-only text corpus
- rejected text corpus
- metrics and report files

## Input

`{SOURCE}`

## Output

- `{paths["strong_pairs"]}`
- `{paths["train_pairs"]}`
- `{paths["dev_pairs"]}`
- `{paths["cross_model_pairs"]}`
- `{paths["same_model_pairs"]}`
- `{paths["chosen_texts"]}`
- `{paths["rejected_texts"]}`
- `{metrics_path}`
- `{report_path}`

## Result

- Strong pairs: `{len(strong_pairs)}`
- Train pairs: `{len(train_pairs)}`
- Dev pairs: `{len(dev_pairs)}`
- Cross-model pairs: `{len(cross_model_pairs)}`
- Same-model pairs: `{len(same_model_pairs)}`

## Rollback

Delete:

`{STAGE12}`
"""

notes = f"""# Stage 12 Notes

## What was done

Stage 11 preference pairs were filtered into a stronger dataset for later RL-lite or preference self-training.

## Why this is necessary

Stage 11 successfully created chosen/rejected pairs, but many pairs compare samples from the same model. This is useful for preference learning, but it should not be over-interpreted as direct proof that one checkpoint is better than another.

Stage 12 separates these cases and creates cleaner training files.

## Important interpretation

- Same-model pairs: useful for sample-level preference learning.
- Cross-model pairs: more useful for checkpoint comparison.
- Chosen-only texts: useful for safe self-training.
- Chosen/rejected pairs: useful for future DPO/RL-lite experiments.

## Recommended next stage

Stage 13 should train a lightweight preference-SFT model using the chosen texts from this stage.

Recommended comparison:

1. Start from `domain_sft_v2_120`
2. Start from `domain_sft_v2_240`
3. Train both on the same chosen-only preference corpus
4. Compare held-out loss and generation diagnostics

## Generated at

{datetime.now().isoformat(timespec="seconds")}
"""

(STAGE12 / "README.md").write_text(readme, encoding="utf-8")
(STAGE12 / "NOTES.md").write_text(notes, encoding="utf-8")

print("===== Stage 12 complete =====")
print(f"Stage folder: {STAGE12}")
print(f"Metrics:      {metrics_path}")
print(f"Report:       {report_path}")
print()
print("===== Summary =====")
print(json.dumps(metrics, indent=2, ensure_ascii=False))
print()
print("===== Report preview =====")
print("\n".join(report[:80]))

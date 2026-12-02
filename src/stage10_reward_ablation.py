import json
import re
import statistics
from pathlib import Path
from datetime import datetime
from collections import Counter, defaultdict

ROOT = Path.home() / "SEDD-TakeHome"
STAGE9 = ROOT / "outputs" / "stage9_reward_candidates"
RAW = STAGE9 / "raw_candidates"

STAGE10 = ROOT / "outputs" / "stage10_reward_ablation"
METRICS = STAGE10 / "metrics"
REPORTS = STAGE10 / "reports"
TOPS = STAGE10 / "top_candidates"

for p in [STAGE10, METRICS, REPORTS, TOPS]:
    p.mkdir(parents=True, exist_ok=True)

readme = """# Stage 10: Reward Function Ablation

## Goal

This stage tests whether the reward-guided generation result is stable under different reward definitions.

Stage 9 used one balanced hand-designed reward function. However, a single reward function may over-favour keyword stuffing, short-term pattern matching, or superficial domain terms. Stage 10 therefore compares several reward variants.

## Input

This stage reuses the raw candidates from Stage 9:

`outputs/stage9_reward_candidates/raw_candidates`

No new model training is performed.

## Reward variants

1. balanced_reward
2. keyword_heavy_reward
3. off_topic_strict_reward
4. anti_repetition_reward
5. clean_symbol_reward
6. coherence_proxy_reward

## Main question

Do different reward functions select similar candidates, or do they disagree strongly?

## Why this matters

If the top candidates remain stable across reward variants, reward-guided selection is more reliable.

If different reward functions choose very different outputs, then the reward function is not yet robust enough for full RL.
"""

notes = """# Stage 10 Notes

## Safety

This stage does not modify previous models or generated samples.

All outputs are saved under:

`outputs/stage10_reward_ablation`

## Interpretation rule

A candidate is considered more robust if it appears near the top under multiple reward definitions.

A model is considered more reliable if it performs well across different reward functions, not only under one reward formula.

## Next possible stage

If reward ablation is stable, the next step can be:

- Stage 11: expanded candidate generation, or
- Stage 11: RL-lite / preference self-training.

If reward ablation is unstable, the next step should be improving the reward function before doing RL.
"""

(STAGE10 / "README.md").write_text(readme, encoding="utf-8")
(STAGE10 / "NOTES.md").write_text(notes, encoding="utf-8")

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
    "loss",
    "probability",
    "data",
    "discrete",
    "generative",
    "training",
]

TARGET_PHRASES = [
    "score entropy",
    "discrete diffusion",
    "diffusion models",
    "denoising",
    "noise",
    "graph",
    "score function",
    "sampling",
]

OFF_TOPIC_TERMS = [
    "police",
    "facebook",
    "wedding",
    "football",
    "guardian",
    "lawyer",
    "murder",
    "president",
    "airport",
    "christmas",
    "qatar",
    "sports",
    "donald",
    "trump",
    "minister",
    "election",
    "shooting",
    "hotel",
    "groom",
    "bride",
]

BAD_LOG_TERMS = [
    "loading weights",
    "futurewarning",
    "hf hub",
    "warning:",
    "cuda",
    "autocast",
    "loading model",
    "loading gpt-2 tokenizer",
    "/home/asus/",
    "[seed]",
]

def clean_text(raw: str) -> str:
    lines = []
    for line in raw.splitlines():
        low = line.lower()
        if any(term in low for term in BAD_LOG_TERMS):
            continue
        lines.append(line)
    return "\n".join(lines).strip()

def words(text: str):
    return re.findall(r"[A-Za-z][A-Za-z\-']*", text.lower())

def count_terms(text: str, terms):
    low = text.lower()
    return sum(low.count(t.lower()) for t in terms)

def repetition_ratio(ws):
    if not ws:
        return 1.0
    return 1.0 - len(set(ws)) / len(ws)

def symbol_ratio(text):
    if not text:
        return 1.0
    symbols = re.findall(r"[^A-Za-z0-9\s.,;:!?()\-'\"]", text)
    return len(symbols) / len(text)

def sentence_quality(text):
    marks = len(re.findall(r"[.!?]", text))
    paragraphs = len([x for x in text.splitlines() if x.strip()])
    score = min(marks, 10)
    if paragraphs >= 2:
        score += 2
    return score

def length_bonus(n):
    if 120 <= n <= 900:
        return 10.0
    if 60 <= n < 120:
        return 2.0
    if n < 60:
        return -20.0
    if n > 1300:
        return -10.0
    return 0.0

def parse_file(path: Path):
    stem = path.stem

    if stem.startswith("domain_sft_v2_120"):
        model = "domain_sft_v2_120"
    elif stem.startswith("domain_sft_v2_240"):
        model = "domain_sft_v2_240"
    else:
        model = "unknown"

    m = re.search(r"seed(\d+)", stem)
    seed = int(m.group(1)) if m else None
    return model, seed

def base_features(path: Path):
    raw = path.read_text(encoding="utf-8", errors="ignore")
    text = clean_text(raw)
    ws = words(text)
    model, seed = parse_file(path)

    return {
        "file": str(path),
        "model": model,
        "seed": seed,
        "text": text,
        "preview": text[:800],
        "words": len(ws),
        "domain_hits": count_terms(text, DOMAIN_TERMS),
        "target_hits": count_terms(text, TARGET_PHRASES),
        "off_topic_hits": count_terms(text, OFF_TOPIC_TERMS),
        "repetition_ratio": repetition_ratio(ws),
        "symbol_ratio": symbol_ratio(text),
        "sentence_quality": sentence_quality(text),
    }

def balanced_reward(x):
    return (
        4.0 * x["domain_hits"]
        + 8.0 * x["target_hits"]
        - 8.0 * x["off_topic_hits"]
        - 60.0 * x["repetition_ratio"]
        - 50.0 * x["symbol_ratio"]
        + length_bonus(x["words"])
        + 1.5 * x["sentence_quality"]
    )

def keyword_heavy_reward(x):
    return (
        7.0 * x["domain_hits"]
        + 15.0 * x["target_hits"]
        - 5.0 * x["off_topic_hits"]
        - 35.0 * x["repetition_ratio"]
        - 30.0 * x["symbol_ratio"]
        + length_bonus(x["words"])
    )

def off_topic_strict_reward(x):
    return (
        4.0 * x["domain_hits"]
        + 8.0 * x["target_hits"]
        - 35.0 * x["off_topic_hits"]
        - 55.0 * x["repetition_ratio"]
        - 50.0 * x["symbol_ratio"]
        + length_bonus(x["words"])
    )

def anti_repetition_reward(x):
    return (
        3.5 * x["domain_hits"]
        + 7.0 * x["target_hits"]
        - 8.0 * x["off_topic_hits"]
        - 150.0 * x["repetition_ratio"]
        - 50.0 * x["symbol_ratio"]
        + length_bonus(x["words"])
        + 1.0 * x["sentence_quality"]
    )

def clean_symbol_reward(x):
    return (
        4.0 * x["domain_hits"]
        + 8.0 * x["target_hits"]
        - 8.0 * x["off_topic_hits"]
        - 60.0 * x["repetition_ratio"]
        - 250.0 * x["symbol_ratio"]
        + length_bonus(x["words"])
    )

def coherence_proxy_reward(x):
    # This is still a rough proxy, not a true semantic coherence model.
    # It rewards reasonable length and sentence structure while penalising off-topic drift and repeated local patterns.
    return (
        3.0 * x["domain_hits"]
        + 6.0 * x["target_hits"]
        + 4.0 * x["sentence_quality"]
        + length_bonus(x["words"])
        - 12.0 * x["off_topic_hits"]
        - 100.0 * x["repetition_ratio"]
        - 80.0 * x["symbol_ratio"]
    )

REWARD_FNS = {
    "balanced_reward": balanced_reward,
    "keyword_heavy_reward": keyword_heavy_reward,
    "off_topic_strict_reward": off_topic_strict_reward,
    "anti_repetition_reward": anti_repetition_reward,
    "clean_symbol_reward": clean_symbol_reward,
    "coherence_proxy_reward": coherence_proxy_reward,
}

paths = sorted(RAW.glob("*.txt"))

if not paths:
    raise SystemExit(f"No Stage 9 raw candidate files found at: {RAW}")

items = [base_features(p) for p in paths]

rankings = {}
for name, fn in REWARD_FNS.items():
    scored = []
    for item in items:
        row = dict(item)
        row["reward_name"] = name
        row["reward_score"] = fn(item)
        scored.append(row)

    ranked = sorted(scored, key=lambda x: x["reward_score"], reverse=True)
    rankings[name] = ranked

    top_file = TOPS / f"top10_{name}.txt"
    with top_file.open("w", encoding="utf-8") as f:
        for i, row in enumerate(ranked[:10], start=1):
            f.write("=" * 90 + "\n")
            f.write(f"Rank {i}\n")
            f.write(f"reward_name: {name}\n")
            f.write(f"model: {row['model']}\n")
            f.write(f"seed: {row['seed']}\n")
            f.write(f"reward_score: {row['reward_score']:.4f}\n")
            f.write(f"domain_hits: {row['domain_hits']}\n")
            f.write(f"target_hits: {row['target_hits']}\n")
            f.write(f"off_topic_hits: {row['off_topic_hits']}\n")
            f.write(f"repetition_ratio: {row['repetition_ratio']:.4f}\n")
            f.write(f"symbol_ratio: {row['symbol_ratio']:.4f}\n")
            f.write("\n")
            f.write(row["text"])
            f.write("\n\n")

# Robustness across reward definitions
appearance = Counter()
best_by_reward = {}

for reward_name, ranked in rankings.items():
    if ranked:
        best = ranked[0]
        key = f"{best['model']}::seed{best['seed']}"
        best_by_reward[reward_name] = {
            "model": best["model"],
            "seed": best["seed"],
            "score": best["reward_score"],
            "file": best["file"],
            "preview": best["preview"],
        }

    for row in ranked[:10]:
        key = f"{row['model']}::seed{row['seed']}"
        appearance[key] += 1

robust_top = []
for key, count in appearance.most_common():
    model, seed_part = key.split("::")
    seed = int(seed_part.replace("seed", ""))
    source = next((x for x in items if x["model"] == model and x["seed"] == seed), None)
    if source:
        robust_top.append({
            "key": key,
            "model": model,
            "seed": seed,
            "top10_appearances": count,
            "features": {k: source[k] for k in [
                "words",
                "domain_hits",
                "target_hits",
                "off_topic_hits",
                "repetition_ratio",
                "symbol_ratio",
                "sentence_quality",
                "file",
                "preview",
            ]},
        })

model_top10_counts = Counter()
model_top1_counts = Counter()

for reward_name, ranked in rankings.items():
    if ranked:
        model_top1_counts[ranked[0]["model"]] += 1
    for row in ranked[:10]:
        model_top10_counts[row["model"]] += 1

# Aggregate score by model for each reward
aggregate_by_reward = {}

for reward_name, ranked in rankings.items():
    grouped = defaultdict(list)
    for row in ranked:
        grouped[row["model"]].append(row["reward_score"])

    aggregate_by_reward[reward_name] = {}
    for model, vals in grouped.items():
        aggregate_by_reward[reward_name][model] = {
            "n": len(vals),
            "mean": statistics.mean(vals),
            "std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
            "min": min(vals),
            "max": max(vals),
        }

result = {
    "created_at": datetime.now().isoformat(timespec="seconds"),
    "stage": "stage10_reward_ablation",
    "input_raw_dir": str(RAW),
    "num_candidates": len(items),
    "reward_functions": list(REWARD_FNS.keys()),
    "best_by_reward": best_by_reward,
    "model_top1_counts": dict(model_top1_counts),
    "model_top10_counts": dict(model_top10_counts),
    "aggregate_by_reward": aggregate_by_reward,
    "robust_top_candidates": robust_top,
}

json_path = METRICS / "stage10_reward_ablation_metrics.json"
json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

# Markdown report
lines = []
lines.append("# Stage 10: Reward Function Ablation Report")
lines.append("")
lines.append(f"Generated at: `{result['created_at']}`")
lines.append("")
lines.append("## 1. Goal")
lines.append("")
lines.append("This stage tests whether the reward-guided generation result is stable under different reward definitions.")
lines.append("")
lines.append("It reuses Stage 9 candidates and does not update model weights.")
lines.append("")
lines.append("## 2. Input")
lines.append("")
lines.append(f"- Raw candidate directory: `{RAW}`")
lines.append(f"- Number of candidates: `{len(items)}`")
lines.append("")
lines.append("## 3. Reward Functions")
lines.append("")
for name in REWARD_FNS:
    lines.append(f"- `{name}`")
lines.append("")
lines.append("## 4. Top-1 Candidate by Reward Function")
lines.append("")
lines.append("| reward function | top model | seed | score |")
lines.append("|---|---|---:|---:|")
for name, best in best_by_reward.items():
    lines.append(f"| {name} | {best['model']} | {best['seed']} | {best['score']:.4f} |")
lines.append("")
lines.append("## 5. Model Top-1 Counts")
lines.append("")
lines.append("| model | top-1 count |")
lines.append("|---|---:|")
for model, count in model_top1_counts.items():
    lines.append(f"| {model} | {count} |")
lines.append("")
lines.append("## 6. Model Top-10 Counts Across All Reward Variants")
lines.append("")
lines.append("| model | top-10 appearances |")
lines.append("|---|---:|")
for model, count in model_top10_counts.items():
    lines.append(f"| {model} | {count} |")
lines.append("")
lines.append("## 7. Aggregate Score by Model and Reward")
lines.append("")
lines.append("| reward | model | n | mean | std | min | max |")
lines.append("|---|---|---:|---:|---:|---:|---:|")
for reward_name, grouped in aggregate_by_reward.items():
    for model, stats in grouped.items():
        lines.append(
            f"| {reward_name} | {model} | {stats['n']} | "
            f"{stats['mean']:.4f} | {stats['std']:.4f} | "
            f"{stats['min']:.4f} | {stats['max']:.4f} |"
        )
lines.append("")
lines.append("## 8. Robust Top Candidates")
lines.append("")
lines.append("A candidate is more robust if it appears in the top 10 under several different reward functions.")
lines.append("")
lines.append("| candidate | model | seed | top10 appearances | domain hits | target hits | off-topic hits | repetition | symbol ratio |")
lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
for row in robust_top[:20]:
    f = row["features"]
    lines.append(
        f"| {row['key']} | {row['model']} | {row['seed']} | {row['top10_appearances']} | "
        f"{f['domain_hits']} | {f['target_hits']} | {f['off_topic_hits']} | "
        f"{f['repetition_ratio']:.4f} | {f['symbol_ratio']:.4f} |"
    )
lines.append("")
lines.append("## 9. Interpretation")
lines.append("")
lines.append("- If the same model dominates both top-1 and top-10 counts across reward variants, that model is a stronger base for later reward-guided generation.")
lines.append("- If the top candidate changes dramatically between reward variants, the reward function is not yet robust enough for full RL.")
lines.append("- If keyword-heavy reward selects different candidates from anti-repetition or off-topic-strict reward, then the system may be vulnerable to reward hacking.")
lines.append("- A good next step is to choose a base checkpoint using both aggregate stability and qualitative inspection, not single-sample reward alone.")
lines.append("")
lines.append("## 10. Recommended Next Step")
lines.append("")
lines.append("If the ablation is stable, proceed to Stage 11: expanded candidate generation or RL-lite preference self-training.")
lines.append("")
lines.append("If the ablation is unstable, improve the reward function before RL by adding stronger coherence penalties or human preference labels.")
lines.append("")

md_path = REPORTS / "stage10_reward_ablation_report.md"
md_path.write_text("\n".join(lines), encoding="utf-8")

robust_path = REPORTS / "robust_top_candidates.txt"
with robust_path.open("w", encoding="utf-8") as f:
    for row in robust_top[:20]:
        f.write("=" * 90 + "\n")
        f.write(f"candidate: {row['key']}\n")
        f.write(f"top10 appearances: {row['top10_appearances']}\n")
        f.write(f"file: {row['features']['file']}\n")
        f.write("\nPreview:\n")
        f.write(row["features"]["preview"])
        f.write("\n\n")

print("===== Stage 10 reward ablation finished =====")
print(f"Stage 10 folder: {STAGE10}")
print(f"Metrics JSON: {json_path}")
print(f"Report MD: {md_path}")
print(f"Robust candidates TXT: {robust_path}")
print()
print("===== Report preview =====")
print(md_path.read_text(encoding="utf-8")[:5000])

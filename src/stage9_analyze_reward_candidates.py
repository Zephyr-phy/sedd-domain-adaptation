import json
import re
import statistics
from pathlib import Path
from datetime import datetime

ROOT = Path.home() / "SEDD-TakeHome"
STAGE9 = ROOT / "outputs" / "stage9_reward_candidates"
RAW = STAGE9 / "raw_candidates"
METRICS = STAGE9 / "metrics"
REPORTS = STAGE9 / "reports"

METRICS.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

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
]

TARGET_PHRASES = [
    "score entropy",
    "discrete diffusion",
    "diffusion models",
    "denoising",
    "noise",
    "graph",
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
]

BAD_LOG_TERMS = [
    "loading weights",
    "futurewarning",
    "hf hub",
    "warning:",
    "cuda",
    "autocast",
]

def clean_text(raw: str) -> str:
    lines = []
    for line in raw.splitlines():
        low = line.lower()

        if any(term in low for term in BAD_LOG_TERMS):
            continue
        if line.startswith("/home/asus/"):
            continue
        if line.startswith("[seed]"):
            continue
        if "loading model" in low:
            continue
        if "loading gpt-2 tokenizer" in low:
            continue

        lines.append(line)

    return "\n".join(lines).strip()

def count_terms(text: str, terms):
    low = text.lower()
    return sum(low.count(t.lower()) for t in terms)

def get_words(text: str):
    return re.findall(r"[A-Za-z][A-Za-z\-']*", text.lower())

def repetition_ratio(words):
    if not words:
        return 1.0
    return 1.0 - len(set(words)) / len(words)

def symbol_ratio(text: str):
    if not text:
        return 1.0
    symbols = re.findall(r"[^A-Za-z0-9\s.,;:!?()\-'\"]", text)
    return len(symbols) / len(text)

def sentence_quality(text: str):
    marks = len(re.findall(r"[.!?]", text))
    return min(marks, 8)

def reward_score(item):
    score = 0.0

    score += 4.0 * item["domain_hits"]
    score += 8.0 * item["target_hits"]

    score -= 8.0 * item["off_topic_hits"]
    score -= 60.0 * item["repetition_ratio"]
    score -= 50.0 * item["symbol_ratio"]

    if 120 <= item["words"] <= 900:
        score += 10.0
    elif item["words"] < 60:
        score -= 20.0
    elif item["words"] > 1200:
        score -= 8.0

    score += 1.5 * item["sentence_quality"]

    return score

def parse_file(path: Path):
    name = path.stem

    if name.startswith("domain_sft_v2_120"):
        model = "domain_sft_v2_120"
    elif name.startswith("domain_sft_v2_240"):
        model = "domain_sft_v2_240"
    else:
        model = "unknown"

    m = re.search(r"seed(\d+)", name)
    seed = int(m.group(1)) if m else None

    return model, seed

items = []

for path in sorted(RAW.glob("*.txt")):
    raw = path.read_text(encoding="utf-8", errors="ignore")
    text = clean_text(raw)
    words = get_words(text)

    model, seed = parse_file(path)

    item = {
        "file": str(path),
        "model": model,
        "seed": seed,
        "words": len(words),
        "domain_hits": count_terms(text, DOMAIN_TERMS),
        "target_hits": count_terms(text, TARGET_PHRASES),
        "off_topic_hits": count_terms(text, OFF_TOPIC_TERMS),
        "repetition_ratio": repetition_ratio(words),
        "symbol_ratio": symbol_ratio(text),
        "sentence_quality": sentence_quality(text),
        "text": text,
        "preview": text[:700],
    }

    item["reward_score"] = reward_score(item)
    items.append(item)

ranked = sorted(items, key=lambda x: x["reward_score"], reverse=True)

groups = {}
for item in items:
    groups.setdefault(item["model"], []).append(item)

aggregates = {}
for model, vals in groups.items():
    aggregates[model] = {}
    for key in [
        "reward_score",
        "domain_hits",
        "target_hits",
        "off_topic_hits",
        "repetition_ratio",
        "symbol_ratio",
        "words",
    ]:
        arr = [float(v[key]) for v in vals]
        aggregates[model][key] = {
            "mean": statistics.mean(arr),
            "std": statistics.pstdev(arr) if len(arr) > 1 else 0.0,
            "min": min(arr),
            "max": max(arr),
        }

result = {
    "created_at": datetime.now().isoformat(timespec="seconds"),
    "stage": "stage9_reward_candidates",
    "num_candidates": len(items),
    "aggregates": aggregates,
    "ranked_candidates": [
        {k: v for k, v in item.items() if k != "text"}
        for item in ranked
    ],
    "best_candidate": ranked[0] if ranked else None,
}

json_path = METRICS / "stage9_reward_candidate_metrics.json"
json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

best_path = REPORTS / "best_reward_candidate.txt"
if ranked:
    best_path.write_text(ranked[0]["text"], encoding="utf-8")

top_path = REPORTS / "top10_reward_candidates.txt"
with top_path.open("w", encoding="utf-8") as f:
    for i, item in enumerate(ranked[:10], start=1):
        f.write("=" * 80 + "\n")
        f.write(f"Rank {i}\n")
        f.write(f"model: {item['model']}\n")
        f.write(f"seed: {item['seed']}\n")
        f.write(f"reward_score: {item['reward_score']:.4f}\n")
        f.write(f"domain_hits: {item['domain_hits']}\n")
        f.write(f"target_hits: {item['target_hits']}\n")
        f.write(f"off_topic_hits: {item['off_topic_hits']}\n")
        f.write(f"repetition_ratio: {item['repetition_ratio']:.4f}\n")
        f.write(f"symbol_ratio: {item['symbol_ratio']:.4f}\n")
        f.write("\n")
        f.write(item["text"])
        f.write("\n\n")

lines = []
lines.append("# Stage 9: Expanded Reward-Guided Candidate Selection Report")
lines.append("")
lines.append(f"Generated at: `{result['created_at']}`")
lines.append("")
lines.append("## 1. Goal")
lines.append("")
lines.append("This stage expands reward-guided generation by sampling many conditional candidates and selecting outputs with a hand-designed reward function.")
lines.append("")
lines.append("Unlike full RL, this stage does not update model weights. It is a safer intermediate step similar to rejection sampling or reward-guided reranking.")
lines.append("")
lines.append("## 2. Aggregate Results")
lines.append("")
lines.append("| model | n | mean reward | std reward | mean domain hits | mean target hits | mean off-topic hits | mean repetition | mean symbol ratio |")
lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")

for model, vals in sorted(groups.items()):
    agg = aggregates[model]
    lines.append(
        f"| {model} | {len(vals)} | "
        f"{agg['reward_score']['mean']:.4f} | "
        f"{agg['reward_score']['std']:.4f} | "
        f"{agg['domain_hits']['mean']:.2f} | "
        f"{agg['target_hits']['mean']:.2f} | "
        f"{agg['off_topic_hits']['mean']:.2f} | "
        f"{agg['repetition_ratio']['mean']:.4f} | "
        f"{agg['symbol_ratio']['mean']:.4f} |"
    )

lines.append("")
lines.append("## 3. Top 10 Candidates")
lines.append("")
lines.append("| rank | model | seed | reward | domain hits | target hits | off-topic hits | repetition | symbol ratio |")
lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")

for i, item in enumerate(ranked[:10], start=1):
    lines.append(
        f"| {i} | {item['model']} | {item['seed']} | "
        f"{item['reward_score']:.4f} | "
        f"{item['domain_hits']} | {item['target_hits']} | {item['off_topic_hits']} | "
        f"{item['repetition_ratio']:.4f} | {item['symbol_ratio']:.4f} |"
    )

lines.append("")
lines.append("## 4. Best Candidate")
lines.append("")
if ranked:
    best = ranked[0]
    lines.append(f"- model: `{best['model']}`")
    lines.append(f"- seed: `{best['seed']}`")
    lines.append(f"- reward score: `{best['reward_score']:.4f}`")
    lines.append(f"- saved text: `{best_path}`")
    lines.append("")
    lines.append("```text")
    lines.append(best["text"][:1500])
    lines.append("```")

lines.append("")
lines.append("## 5. Interpretation")
lines.append("")
lines.append("- If the best candidates mostly come from one checkpoint, that checkpoint should be used as the main base model for the next stage.")
lines.append("- If reward-selected outputs show lower off-topic drift than ordinary conditional outputs, the reward-guided route is useful.")
lines.append("- If the selected outputs only repeat keywords without better coherence, the reward function needs improvement before full RL.")
lines.append("")
lines.append("## 6. Next Recommended Step")
lines.append("")
lines.append("The next recommended stage is reward-function ablation: compare several reward definitions and check whether they select similar or different candidates.")
lines.append("")
lines.append("Possible reward variants:")
lines.append("")
lines.append("1. keyword-heavy reward")
lines.append("2. repetition-penalty-heavy reward")
lines.append("3. off-topic-penalty-heavy reward")
lines.append("4. balanced reward")
lines.append("")
lines.append("After reward-function ablation, the project can move to RL-lite / preference self-training.")
lines.append("")

md_path = REPORTS / "stage9_reward_candidates_report.md"
md_path.write_text("\n".join(lines), encoding="utf-8")

print("===== Stage 9 analysis finished =====")
print(f"Metrics JSON: {json_path}")
print(f"Report MD: {md_path}")
print(f"Best candidate TXT: {best_path}")
print(f"Top 10 TXT: {top_path}")
print()
print("===== Report preview =====")
print(md_path.read_text(encoding="utf-8")[:3500])

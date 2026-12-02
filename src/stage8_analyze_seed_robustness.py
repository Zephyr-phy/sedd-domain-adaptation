import json
import re
import statistics
from pathlib import Path
from datetime import datetime

ROOT = Path.home() / "SEDD-TakeHome"
STAGE8 = ROOT / "outputs" / "stage8_seed_robustness"
RAW = STAGE8 / "raw_samples"
METRICS = STAGE8 / "metrics"
REPORTS = STAGE8 / "reports"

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
]

def clean_text(raw: str) -> str:
    lines = []
    for line in raw.splitlines():
        low = line.lower()
        if "futurewarning" in low:
            continue
        if "warning:" in low and "hf hub" in low:
            continue
        if line.startswith("/home/asus/"):
            continue
        if "loading weights from local directory" in low:
            continue
        if "loading model" in low:
            continue
        if "loading gpt-2 tokenizer" in low:
            continue
        if line.startswith("[seed]"):
            continue
        lines.append(line)
    return "\n".join(lines).strip()

def count_terms(text: str, terms):
    low = text.lower()
    return sum(low.count(t.lower()) for t in terms)

def repetition_ratio(words):
    if not words:
        return 0.0
    return 1.0 - len(set(words)) / len(words)

def symbol_ratio(text: str):
    if not text:
        return 0.0
    symbols = re.findall(r"[^A-Za-z0-9\s.,;:!?()\-'\"]", text)
    return len(symbols) / len(text)

def diagnostic_score(domain_hits, topic_hits, off_topic_hits, rep, sym, words):
    score = 0.0
    score += 3.0 * domain_hits
    score += 6.0 * topic_hits
    score -= 6.0 * off_topic_hits
    score -= 45.0 * rep
    score -= 35.0 * sym
    score += min(words / 120.0, 5.0)
    return score

def parse_name(path: Path):
    name = path.stem
    mode = "conditional" if "_conditional_" in name else "unconditional"

    if name.startswith("domain_sft_v2_120"):
        model = "domain_sft_v2_120"
    elif name.startswith("domain_sft_v2_240"):
        model = "domain_sft_v2_240"
    else:
        model = "unknown"

    m = re.search(r"seed(\d+)", name)
    seed = int(m.group(1)) if m else None

    return model, mode, seed

samples = []

for path in sorted(RAW.glob("*.txt")):
    raw = path.read_text(encoding="utf-8", errors="ignore")
    text = clean_text(raw)
    words_list = re.findall(r"[A-Za-z][A-Za-z\-']*", text.lower())

    domain_hits = count_terms(text, DOMAIN_TERMS)
    topic_hits = count_terms(text, ["score entropy", "discrete diffusion", "denoising", "noise", "graph"])
    off_topic_hits = count_terms(text, OFF_TOPIC_TERMS)
    rep = repetition_ratio(words_list)
    sym = symbol_ratio(text)
    sent_marks = len(re.findall(r"[.!?]", text))

    model, mode, seed = parse_name(path)

    item = {
        "file": str(path),
        "model": model,
        "mode": mode,
        "seed": seed,
        "words": len(words_list),
        "domain_hits": domain_hits,
        "topic_hits": topic_hits,
        "off_topic_hits": off_topic_hits,
        "repetition_ratio": rep,
        "symbol_ratio": sym,
        "sentence_marks": sent_marks,
        "diagnostic_score": diagnostic_score(
            domain_hits, topic_hits, off_topic_hits, rep, sym, len(words_list)
        ),
        "preview": text[:500],
    }
    samples.append(item)

groups = {}
for item in samples:
    key = f"{item['model']}::{item['mode']}"
    groups.setdefault(key, []).append(item)

aggregates = {}

for key, items in groups.items():
    aggregates[key] = {}
    for metric in [
        "words",
        "domain_hits",
        "topic_hits",
        "off_topic_hits",
        "repetition_ratio",
        "symbol_ratio",
        "sentence_marks",
        "diagnostic_score",
    ]:
        values = [float(x[metric]) for x in items]
        aggregates[key][metric] = {
            "mean": statistics.mean(values),
            "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
            "min": min(values),
            "max": max(values),
        }

result = {
    "created_at": datetime.now().isoformat(timespec="seconds"),
    "stage": "stage8_seed_robustness",
    "samples": samples,
    "aggregates": aggregates,
}

json_path = METRICS / "stage8_seed_robustness_metrics.json"
json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

lines = []
lines.append("# Stage 8: Seed Robustness Report")
lines.append("")
lines.append(f"Generated at: `{result['created_at']}`")
lines.append("")
lines.append("## 1. Goal")
lines.append("")
lines.append("This stage checks whether selected domain-SFT checkpoints remain stable across different random seeds.")
lines.append("")
lines.append("The evaluation focuses on generation stability rather than training loss alone.")
lines.append("")
lines.append("## 2. Compared Models")
lines.append("")
lines.append("- `domain_sft_v2_120`")
lines.append("- `domain_sft_v2_240`")
lines.append("")
lines.append("## 3. Aggregate Diagnostics")
lines.append("")
lines.append("| model/mode | n | mean diagnostic | std diagnostic | mean domain hits | mean off-topic hits | mean repetition | mean symbol ratio |")
lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")

for key, agg in sorted(aggregates.items()):
    n = len(groups[key])
    lines.append(
        f"| {key} | {n} | "
        f"{agg['diagnostic_score']['mean']:.4f} | "
        f"{agg['diagnostic_score']['std']:.4f} | "
        f"{agg['domain_hits']['mean']:.2f} | "
        f"{agg['off_topic_hits']['mean']:.2f} | "
        f"{agg['repetition_ratio']['mean']:.4f} | "
        f"{agg['symbol_ratio']['mean']:.4f} |"
    )

lines.append("")
lines.append("## 4. Per-Seed Diagnostics")
lines.append("")
lines.append("| model | mode | seed | words | domain hits | topic hits | off-topic hits | repetition | symbol ratio | diagnostic score |")
lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")

for item in sorted(samples, key=lambda x: (x["model"], x["mode"], x["seed"])):
    lines.append(
        f"| {item['model']} | {item['mode']} | {item['seed']} | "
        f"{item['words']} | {item['domain_hits']} | {item['topic_hits']} | "
        f"{item['off_topic_hits']} | {item['repetition_ratio']:.4f} | "
        f"{item['symbol_ratio']:.4f} | {item['diagnostic_score']:.4f} |"
    )

lines.append("")
lines.append("## 5. Interpretation")
lines.append("")
lines.append("This stage should be interpreted together with the previous training-step ablation.")
lines.append("")
lines.append("- If a checkpoint has low held-out loss but unstable generation across seeds, it should not be selected only by loss.")
lines.append("- If a checkpoint has slightly higher loss but more stable conditional outputs, it may be better for demonstration and reward-guided generation.")
lines.append("- Conditional generation is expected to have higher topic relevance than unconditional generation.")
lines.append("- Reward-guided generation should be applied after this stage to the more stable checkpoint.")
lines.append("")
lines.append("## 6. Next Recommended Step")
lines.append("")
lines.append("Use the better checkpoint from this seed-robustness analysis as the base model for a larger reward-guided generation experiment.")
lines.append("")
lines.append("Recommended next stage:")
lines.append("")
lines.append("- increase reward-guided candidates from 8 to 32 or 64")
lines.append("- compare reward-selected outputs against ordinary conditional outputs")
lines.append("- keep both quantitative diagnostics and qualitative text previews")
lines.append("")

md_path = REPORTS / "stage8_seed_robustness_report.md"
md_path.write_text("\n".join(lines), encoding="utf-8")

notes = []
notes.append("# Stage 8 Notes")
notes.append("")
notes.append("## What was done")
notes.append("")
notes.append("- Created seeded sampling versions of the original generation scripts.")
notes.append("- Kept the original scripts unchanged for rollback safety.")
notes.append("- Generated unconditional and conditional samples across multiple random seeds.")
notes.append("- Compared two candidate domain-SFT checkpoints.")
notes.append("- Produced JSON metrics and a Markdown report.")
notes.append("")
notes.append("## Important paths")
notes.append("")
notes.append(f"- raw samples: `{RAW}`")
notes.append(f"- metrics JSON: `{json_path}`")
notes.append(f"- report: `{md_path}`")
notes.append("")
notes.append("## Interpretation rule")
notes.append("")
notes.append("The best checkpoint should not be chosen by training loss alone. It should also show stable topic relevance, low off-topic drift, and acceptable repetition across seeds.")
notes.append("")
notes_path = STAGE8 / "NOTES.md"
notes_path.write_text("\n".join(notes), encoding="utf-8")

print("===== Stage 8 analysis finished =====")
print(f"Metrics JSON: {json_path}")
print(f"Report MD: {md_path}")
print(f"Notes MD: {notes_path}")
print()
print("===== Report preview =====")
print(md_path.read_text(encoding="utf-8")[:3000])

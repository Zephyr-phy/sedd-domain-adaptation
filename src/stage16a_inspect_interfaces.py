from pathlib import Path
from datetime import datetime
import re
import json

ROOT = Path.home() / "SEDD-TakeHome"
REPO = ROOT / "external" / "Score-Entropy-Discrete-Diffusion"
OUT = ROOT / "outputs" / "stage16_dpo_proxy_preflight"
REPORTS = OUT / "reports"
METRICS = OUT / "metrics"
DATA = OUT / "data"

for p in [REPORTS, METRICS, DATA]:
    p.mkdir(parents=True, exist_ok=True)

FILES_TO_CHECK = [
    REPO / "mini_sft.py",
    REPO / "domain_sft_v2_ablation.py",
    REPO / "eval_sft_loss.py",
    REPO / "load_model.py",
    REPO / "losses.py",
    REPO / "model" / "utils.py",
    REPO / "model" / "transformer.py",
]

patterns = {
    "function_defs": r"^\s*def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(",
    "class_defs": r"^\s*class\s+([a-zA-Z_][a-zA-Z0-9_]*)",
    "loss_mentions": r"(loss|score_entropy|cross_entropy|backward|optimizer|AdamW)",
    "model_forward": r"(model\(|forward\(|logits|score)",
    "tokenizer_encode": r"(tokenizer|encode|input_ids|seq_len)",
}

summary = {}

for file in FILES_TO_CHECK:
    item = {
        "exists": file.exists(),
        "path": str(file),
        "function_defs": [],
        "class_defs": [],
        "loss_mentions": [],
        "model_forward": [],
        "tokenizer_encode": [],
    }

    if file.exists():
        text = file.read_text(encoding="utf-8", errors="ignore").splitlines()
        for idx, line in enumerate(text, start=1):
            for key, pat in patterns.items():
                m = re.search(pat, line)
                if m:
                    if key in ["function_defs", "class_defs"]:
                        item[key].append({"line": idx, "name": m.group(1), "text": line.strip()})
                    else:
                        if len(item[key]) < 40:
                            item[key].append({"line": idx, "text": line.strip()})

    summary[file.name] = item

json_path = METRICS / "stage16a_interface_summary.json"
json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

md = []
md.append("# Stage 16A: DPO-style Preference Proxy Preflight")
md.append("")
md.append(f"Generated at: `{datetime.now().isoformat(timespec='seconds')}`")
md.append("")
md.append("## Goal")
md.append("")
md.append("This stage checks whether the current SEDD codebase exposes enough training/loss utilities to implement a DPO-style or preference-contrastive proxy objective.")
md.append("")
md.append("It does **not** update model weights.")
md.append("")
md.append("## Why this preflight is needed")
md.append("")
md.append("Standard DPO assumes an autoregressive language model with sequence log-probabilities. SEDD is a discrete diffusion model, so we need to identify how the current implementation computes score-entropy loss before writing a safe pairwise objective.")
md.append("")
md.append("## Files inspected")
md.append("")

for name, item in summary.items():
    md.append(f"### {name}")
    md.append(f"- exists: `{item['exists']}`")
    md.append(f"- path: `{item['path']}`")

    if item["function_defs"]:
        md.append("- functions:")
        for f in item["function_defs"][:20]:
            md.append(f"  - line {f['line']}: `{f['name']}`")

    if item["loss_mentions"]:
        md.append("- selected loss/training mentions:")
        for f in item["loss_mentions"][:12]:
            clean = f["text"].replace("|", "\\|")
            md.append(f"  - line {f['line']}: `{clean}`")

    md.append("")

md.append("## Next decision")
md.append("")
md.append("If the existing scripts expose a reusable per-batch score-entropy loss, Stage 16B should implement a pairwise preference objective:")
md.append("")
md.append("```text")
md.append("total_loss = chosen_loss + alpha * max(0, margin - (rejected_loss - chosen_loss))")
md.append("```")
md.append("")
md.append("If the loss is too deeply embedded in the training scripts, Stage 16B should first refactor the loss calculation into a reusable helper before attempting preference optimization.")
md.append("")

report_path = REPORTS / "stage16a_preflight_report.md"
report_path.write_text("\n".join(md), encoding="utf-8")

notes = []
notes.append("# Stage 16A Notes")
notes.append("")
notes.append("Stage 16A is a safety step before DPO-style training.")
notes.append("")
notes.append("No previous checkpoints are modified.")
notes.append("")
notes.append("Rollback: simply delete:")
notes.append("")
notes.append("```text")
notes.append(str(OUT))
notes.append("```")
notes.append("")
notes.append("Important question for Stage 16B:")
notes.append("")
notes.append("- Can we compute score-entropy loss separately for chosen and rejected texts?")
notes.append("- Can we backpropagate through chosen_loss and pairwise margin loss?")
notes.append("- Can we save the resulting checkpoint separately without overwriting earlier models?")
notes.append("")

notes_path = OUT / "NOTES.md"
notes_path.write_text("\n".join(notes), encoding="utf-8")

print("===== Stage 16A finished =====")
print("Summary JSON:", json_path)
print("Report MD:", report_path)
print("Notes MD:", notes_path)
print("")
print("Preview:")
print(report_path.read_text(encoding="utf-8")[:3000])

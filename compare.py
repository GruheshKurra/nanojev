"""Stage 1 summary: per-seed scores and paired, workflow-stratified case-bootstrap intervals for the declared comparisons."""

import json
import random
import statistics
from pathlib import Path

import numpy as np

from finetune import TYPED, split
from nanojev.metrics import summarise
from nanojev.scoring import typed_row
from nanojev.typed_decisions import load_typed_decisions

SEEDS = (0, 1, 2)
ARMS = {
    "0 tokens": "ft1-0tok",
    "10M": "ft1-10m",
    "100M": "ft1-100m",
    "300M": "ft1-300m",
    "1B": "ft1-1b",
    "Ettin-17M": "ft1-ettin",
}
BASELINES = {"uniform": "runs/baseline-uniform.json", "prior": "runs/baseline-prior.json", "TF-IDF": "runs/baseline-tfidf.json"}
# Declared before any stage 1 fine-tuning result was seen.
COMPARISONS = [("1B", "0 tokens"), ("1B", "300M"), ("1B", "Ettin-17M"), ("1B", "TF-IDF")]
METRICS = ("correct", "kl", "brier")
RESAMPLES = 2000

val = split(load_typed_decisions("train", TYPED))["val"]
index = {q.id: q for q in val}


def rows(path, kind):
    preds = json.loads(Path(path).read_text())
    assert [p["id"] for p in preds] == [q.id for q in val]
    return [typed_row(index[p["id"]], p[kind]) for p in preds]


def per_question(row_sets):
    """Mean over seeds of each metric, one value per question."""
    return {m: np.mean([[float(r[m]) for r in rs] for rs in row_sets], axis=0) for m in METRICS}


runs, table = {}, []
for arm, prefix in ARMS.items():
    paths = [f"runs/{prefix}-s{s}/predictions.json" for s in SEEDS]
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        print(f"skipping {arm}: missing {missing}")
        continue
    for kind in ("raw", "calibrated"):
        seeds = [summarise(rows(p, kind)) for p in paths]
        line = {"arm": arm, "kind": kind}
        for m in ("accuracy", "kl_from_gold", "brier", "ece"):
            values = [s[m] for s in seeds]
            line[m] = f"{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}"
            line[m + "_seeds"] = " / ".join(f"{v:.3f}" for v in values)
        table.append(line)
    runs[arm] = per_question([rows(p, "calibrated") for p in paths])
for name, path in BASELINES.items():
    s = summarise(rows(path, "calibrated"))
    table.append({"arm": name, "kind": "-", **{m: f"{s[m]:.3f}" for m in ("accuracy", "kl_from_gold", "brier", "ece")}})
    runs[name] = per_question([rows(path, "calibrated")])

cases_by_workflow = {}
for i, q in enumerate(val):
    cases_by_workflow.setdefault(q.family, {}).setdefault(q.case, []).append(i)

rng = random.Random(0)
draws = []
for _ in range(RESAMPLES):
    picked = []
    for workflow in sorted(cases_by_workflow):
        cases = sorted(cases_by_workflow[workflow])
        for case in rng.choices(cases, k=len(cases)):
            picked += cases_by_workflow[workflow][case]
    draws.append(np.array(picked))

lines = ["# Stage 1 learning curve (validation, developmental)", "",
         "Validation picks the best epoch and is also reported, so these are not unbiased estimates. Test split unread.", "",
         "| Arm | Probabilities | Accuracy | KL | Brier | ECE | Accuracy per seed |", "|---|---|---|---|---|---|---|"]
for t in table:
    lines.append(f"| {t['arm']} | {t['kind']} | {t['accuracy']} | {t['kl_from_gold']} | {t['brier']} | {t['ece']} | {t.get('accuracy_seeds', '')} |")
lines += ["", f"Paired differences, first minus second, 95% workflow-stratified case bootstrap ({RESAMPLES} resamples):", "",
          "| Comparison | Accuracy | KL | Brier |", "|---|---|---|---|"]
for a, b in COMPARISONS:
    if a not in runs or b not in runs:
        continue
    cells = []
    for m in METRICS:
        diff = runs[a][m] - runs[b][m]
        boot = [diff[d].mean() for d in draws]
        low, high = np.percentile(boot, [2.5, 97.5])
        cells.append(f"{diff.mean():+.3f} [{low:+.3f}, {high:+.3f}]")
    lines.append(f"| {a} vs {b} | " + " | ".join(cells) + " |")

Path("runs/stage1-summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

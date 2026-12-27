"""Score fine-tuned models on policytest.py. Raw probabilities, two-way between the rule's two routes.

Pass and fail lines, set before any model was scored, on policy pairs (same case, only the rule changes):
  follows the rule   both-right at least 0.80
  does not follow    both-right below 0.50 (a model that ignores the rule scores 0, guessing scores 0.25)
"""

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from finetune import ETTIN, MAX_LEN
from nanojev.format import QuestionTokenizer
from nanojev.heads import load_decision_model
from nanojev.predict import predict_logits
from nanojev.utils import device
from policytest import KINDS, build, trained_questions

ARMS = ["0tok", "10m", "100m", "300m", "1b", "ettin"]
SEEDS = (0, 1, 2)
out = Path("runs/policytest")
out.mkdir(parents=True, exist_ok=True)
items = build(trained_questions())


def predict(name):
    path = out / f"{name}.json"
    digest = hashlib.sha256(Path(f"runs/{name}/final.pt").read_bytes()).hexdigest()
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get("checkpoint") == digest:
            assert saved["rows"].keys() == {i["q"].id for i in items}
            return saved["rows"]
    repo, revision = ETTIN.split("@")
    qtok = QuestionTokenizer(AutoTokenizer.from_pretrained(repo, revision=revision), MAX_LEN, strict=True)
    dev = device()
    model = load_decision_model(f"runs/{name}/final.pt").to(dev).eval()
    rows = {}
    for i, logits in zip(items, predict_logits(model, qtok, [i["q"] for i in items], 32, dev), strict=True):
        rows[i["q"].id] = torch.softmax(logits.float(), -1).tolist()
    path.write_text(json.dumps({"checkpoint": digest, "rows": rows}))
    return rows


def group_metrics(probs):
    """Per group: metrics for each (ask, control), so groups can be bootstrapped."""
    cells = defaultdict(dict)
    for i in items:
        names = [o.name for o in i["q"].options]
        p = probs[i["q"].id]
        a, h = p[names.index(i["auto_name"])], p[names.index(i["human_name"])]
        right_name = i["auto_name"] if i["auto"] else i["human_name"]
        cells[(i["ask"], i["control"], i["group"])][i["cell"]] = {
            "p": a / (a + h), "auto": i["auto"], "kind": i["kind"],
            "right": a > h if i["auto"] else h > a, "strict": names[int(np.argmax(p))] == right_name}
    rows = defaultdict(dict)
    for (ask, control, group), c in cells.items():
        kind = c[0]["kind"]
        pairs = [(0, 1)] if kind == "limit" else [(0, 1), (2, 3)]
        signed = [(c[x]["p"] - c[y]["p"]) * (1 if c[x]["auto"] else -1) for x, y in pairs]
        rows[(ask, control)][group] = {
            "kind": kind,
            "accuracy": np.mean([v["right"] for v in c.values()]),
            "strict": np.mean([v["strict"] for v in c.values()]),
            "pair": np.mean([c[x]["right"] and c[y]["right"] for x, y in pairs]),
            "direction": np.mean([(s > 0) + 0.5 * (s == 0) for s in signed]),
            "shift": np.mean(signed), "moved": np.mean(np.abs(signed)),
            "all4": all(v["right"] for v in c.values())}
    return rows


# Declared before any policy-trained model was scored: (runs, runs).
COMPARISONS = [("ft2-1b", "ft2rep-1b"), ("ft2-1b", "ft1-1b"), ("ft2-1b", "ft2-0tok"), ("ft2-1b", "ft2-ettin")]
METRICS = ["accuracy", "strict", "pair", "direction", "shift", "moved", "all4"]
rng = np.random.default_rng(0)
arms = sys.argv[1].split(",") if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else ARMS
PREFIX = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "ft1"
lines = [f"# Policy-pair test: {len({i['group'] for i in items})} groups, {len(items)} questions", "",
         "Two-way accuracy guesses at 0.50, pair at 0.25, direction at 0.50, all4 at 0.06. Ignoring the rule gives pair 0.", ""]
for control in ("rule", "told"):
    for ask in ("trained", "direct"):
        lines += [f"## {'Rule must be applied' if control == 'rule' else 'Control: route stated outright'}, "
                  f"{'training question' if ask == 'trained' else 'direct yes/no question'}", "",
                  "| Arm | Accuracy | All-option accuracy | Pair both right [95% CI] | Per seed | Direction [95% CI] | Mean shift | Mean change | All 4 right |"
                  + "".join(f" Pair: {k} |" for k in KINDS), "|---" * (9 + len(KINDS)) + "|"]
        for arm in arms:
            seeds = [group_metrics(predict(f"{PREFIX}-{arm}-s{s}"))[(ask, control)] for s in SEEDS]
            groups = sorted(seeds[0])
            m = {k: np.array([[float(r[g][k]) for g in groups] for r in seeds]) for k in METRICS}
            strata = defaultdict(list)
            for n, g in enumerate(groups):
                strata[g.rsplit("/", 1)[0]].append(n)
            boot = np.array([np.concatenate([rng.choice(v, len(v)) for v in strata.values()]) for _ in range(2000)])

            def interval(k):
                low, high = np.percentile(m[k].mean(0)[boot].mean(1), [2.5, 97.5])
                return f"{m[k].mean():.3f} [{low:.3f}, {high:.3f}]"

            kinds = np.array([seeds[0][g]["kind"] for g in groups])
            lines.append(f"| {arm} | {m['accuracy'].mean():.3f} | {m['strict'].mean():.3f} | {interval('pair')} | "
                         + " / ".join(f"{v:.2f}" for v in m["pair"].mean(1)) + f" | {interval('direction')} | "
                         f"{m['shift'].mean():+.3f} | {m['moved'].mean():.3f} | {m['all4'].mean():.3f} |"
                         + "".join(f" {m['pair'][:, kinds == k].mean():.3f} |" for k in KINDS))
        lines.append("")
if PREFIX == "ft2":
    lines += ["## Declared comparisons: policy pairs both right, first minus second", "",
              "95% intervals resample test groups and average the three seeds, so they leave out seed-to-seed variation.", "",
              "| Comparison | Training question | Direct question |", "|---|---|---|"]
    for one, two in COMPARISONS:
        cells = []
        for ask in ("trained", "direct"):
            means = []
            for runs in (one, two):
                seeds = [group_metrics(predict(f"{runs}-s{s}"))[(ask, "rule")] for s in SEEDS]
                groups = sorted(seeds[0])
                means.append(np.mean([[r[g]["pair"] for g in groups] for r in seeds], axis=0))
            diff = means[0] - means[1]
            strata = defaultdict(list)
            for n, g in enumerate(groups):
                strata[g.rsplit("/", 1)[0]].append(n)
            boot = [diff[np.concatenate([rng.choice(v, len(v)) for v in strata.values()])].mean() for _ in range(2000)]
            low, high = np.percentile(boot, [2.5, 97.5])
            cells.append(f"{diff.mean():+.3f} [{low:+.3f}, {high:+.3f}]")
        lines.append(f"| {one} vs {two} | " + " | ".join(cells) + " |")
    lines.append("")
Path("runs/policytest/summary.md" if PREFIX == "ft1" else f"runs/policytest/summary-{PREFIX}.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

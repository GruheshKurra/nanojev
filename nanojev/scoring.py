"""Typed Decisions scoring against the untouched, ordered gold dictionary.

Upstream kernels from LocalLLaMA/typed-decisions, Apache-2.0 (see LICENSE).
https://huggingface.co/datasets/LocalLLaMA/typed-decisions/blob/46f05ba64c502a7b9a12ce44be2c9053ab52d62f/bench/score_with_jobs.py
Only score_one and the ten-bin ECE block are included. The ECE block is
wrapped in a function. No server, download or job code is imported.
"""

import math
from collections import Counter

from nanojev.metrics import score_mae
from nanojev.metrics import score_one as local_score

SCORER_REVISION = "46f05ba64c502a7b9a12ce44be2c9053ab52d62f"


# fmt: off
def score_one(pred, gold):
    opts = list(gold["probabilities"].keys())
    g = [float(gold["probabilities"][o]) for o in opts]
    if gold["type"] == "noul":  # engines report yes/no; gold uses true/false
        pred = dict(pred)
        pred["probabilities"] = {
            {"yes": "true", "no": "false"}.get(k, k): v for k, v in pred["probabilities"].items()
        }
    p = [float(pred["probabilities"].get(o, 0.0)) for o in opts]
    s = sum(p)
    p = [v / s for v in p] if s > 0 else [1.0 / len(opts)] * len(opts)
    am_p = p.index(max(p))
    am_g = g.index(max(g))
    kl = sum(gi * math.log(gi / max(pi, 1e-9)) for gi, pi in zip(g, p) if gi > 0)
    brier = sum((pi - gi) ** 2 for pi, gi in zip(p, g))
    return am_p == am_g, kl, brier, max(p), dict(zip(opts, p))


def reference_ece(accs, confs):
    n = len(accs)
    n_bins = 10
    bin_hits = [0] * n_bins
    bin_total = [0] * n_bins
    bin_conf = [0.0] * n_bins
    for ok, conf in zip(accs, confs):
        b = min(int(conf * n_bins), n_bins - 1)
        bin_total[b] += 1
        bin_hits[b] += int(ok)
        bin_conf[b] += conf
    ece = 0.0
    for b in range(n_bins):
        if bin_total[b]:
            ece += bin_total[b] / n * abs(bin_hits[b] / bin_total[b] - bin_conf[b] / bin_total[b])
    return ece
# fmt: on


def require_cases(items, expected):
    counts = Counter(q.case for q in items)
    if (
        None in counts
        or len(counts) != expected
        or set(counts.values()) != {5}
        or len({q.id for q in items}) != expected * 5
    ):
        raise ValueError(f"expected {expected} complete, unique cases")


def tie_order(q):
    """Score ties in published label order without reordering ordinal inputs."""
    names = [o.name for o in q.options]
    if q.gold_order is None:
        return list(range(len(names)))
    if len(set(names)) != len(names) or sorted(q.gold_order) != sorted(names):
        raise ValueError(f"bad gold order {q.id}")
    return [names.index(label) for label in q.gold_order]


def typed_row(q, p):
    order = tie_order(q)
    if not q.reference_gold or q.reference_gold["type"] != q.qtype:
        raise ValueError(f"missing original gold {q.id}")
    pred = {"probabilities": {o.name: float(v) for o, v in zip(q.options, p, strict=True)}}
    ok, kl, brier, confidence, aligned = score_one(pred, q.reference_gold)
    row = local_score([p[i] for i in order], [q.target[i] for i in order])
    rename = {"yes": "true", "no": "false"} if q.qtype == "noul" else {}
    names = [rename.get(q.options[i].name, q.options[i].name) for i in order]
    if list(aligned) != names or [float(q.reference_gold["probabilities"][n]) for n in names] != [
        q.target[i] for i in order
    ]:
        raise ValueError(f"reference labels changed {q.id}")
    if row["correct"] != ok or any(
        abs(row[k] - v) > 1e-12 for k, v in [("kl", kl), ("brier", brier), ("confidence", confidence)]
    ):
        raise ValueError(f"reference mismatch {q.id}")
    if q.qtype == "score":
        row["mae"] = score_mae(p, q.target)
    return row


def verify_ece(rows, summary):
    value = reference_ece([r["correct"] for r in rows], [r["confidence"] for r in rows])
    if not math.isclose(value, summary["ece"], rel_tol=0, abs_tol=1e-10):
        raise ValueError("reference ECE mismatch")

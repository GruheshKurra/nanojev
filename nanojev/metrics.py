"""Metrics. accuracy, KL, Brier and ECE follow the typed-decisions scorer (bench/score_with_jobs.py)."""

import math

import numpy as np


def score_one(p, g):
    """One decision. p and g are probability lists in the same option order."""
    if (
        len(p) != len(g)
        or len(p) < 2
        or any(not 0 <= v <= 1 for v in (*p, *g))
        or abs(sum(p) - 1) > 1e-4
        or abs(sum(g) - 1) > 1e-4
    ):
        raise ValueError("expected matched finite probability vectors")
    total = sum(p)
    p = [v / total for v in p]
    predicted, gold = p.index(max(p)), g.index(max(g))
    kl = sum(gi * math.log(gi / max(pi, 1e-9)) for gi, pi in zip(g, p) if gi > 0)
    brier = sum((pi - gi) ** 2 for pi, gi in zip(p, g))
    soft = sum(min(pi, gi) for pi, gi in zip(p, g))
    return {"correct": predicted == gold, "kl": kl, "brier": brier, "confidence": max(p), "soft": soft}


def ece(correct, confidence, bins=10):
    """Top-label ECE with equal-width bins. Empty bins are dropped."""
    correct, confidence = np.asarray(correct, dtype=float), np.asarray(confidence, dtype=float)
    if (
        not correct.size
        or correct.shape != confidence.shape
        or bins < 1
        or not np.isin(correct, [0, 1]).all()
        or not ((confidence >= 0) & (confidence <= 1)).all()
    ):
        raise ValueError("ECE requires paired non-empty correctness and probability vectors")
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        selected = index == b
        if selected.any():
            total += selected.mean() * abs(correct[selected].mean() - confidence[selected].mean())
    return float(total)


def summarise(rows):
    """Aggregate score_one rows."""
    if not rows:
        return {"n": 0}
    correct = [r["correct"] for r in rows]
    confidence = [r["confidence"] for r in rows]
    return {
        "n": len(rows),
        "accuracy": float(np.mean(correct)),
        "soft_accuracy": float(np.mean([r["soft"] for r in rows])),
        "kl_from_gold": float(np.mean([r["kl"] for r in rows])),
        "brier": float(np.mean([r["brier"] for r in rows])),
        "ece": ece(correct, confidence),
    }


def score_mae(p, g):
    """Absolute gap between predicted and gold expected level."""
    levels = range(len(p))
    return abs(sum(i * p[i] for i in levels) - sum(i * g[i] for i in levels))


def auroc(labels, scores):
    """Rank-based AUROC, with ties sharing their average rank."""
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    if labels.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("invalid AUROC inputs")
    if not labels.any() or labels.all():
        return None
    order = np.argsort(scores)
    sorted_scores = scores[order]
    ranks = np.empty(len(scores))
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    positives, negatives = labels.sum(), (~labels).sum()
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def bootstrap_accuracy(rows, cases, resamples=1000, seed=0):
    """95 percent interval for accuracy, resampling cases rather than decisions."""
    by_case = {}
    for row, case in zip(rows, cases):
        by_case.setdefault(case, []).append(row["correct"])
    groups = [np.asarray(v, dtype=float) for v in by_case.values()]
    hits, sizes = np.array([g.sum() for g in groups]), np.array([len(g) for g in groups])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(groups), size=(resamples, len(groups)))
    stats = hits[draws].sum(1) / sizes[draws].sum(1)
    low, high = np.percentile(stats, [2.5, 97.5])
    return {"low": float(low), "high": float(high), "resamples": resamples}

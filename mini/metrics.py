"""Analysis on saved predictions only. The sampling unit for rules is a complete case."""

import math
from collections import defaultdict

import numpy as np

from mini.benchmark import CROSS, STABLE, VIEWS
from mini.protocol import require
from nanojev.metrics import auroc, bootstrap_accuracy, summarise
from nanojev.scoring import SCORER_REVISION, require_cases, typed_row, verify_ece


def probability(p, k):
    require(
        isinstance(p, (list, tuple, np.ndarray))
        and len(p) == k
        and all(not isinstance(v, bool) and 0 <= v <= 1 for v in p)
        and abs(sum(p) - 1) < 1e-5,
        "invalid probabilities",
    )
    return p


def quality(rows):
    if not rows:
        return {"n": 0, "auroc": None}
    ok = [r["correct"] for r in rows]
    conf = [r["confidence"] for r in rows]
    bins = [[] for _ in range(10)]
    for c, y in zip(conf, ok):
        bins[min(int(c * 10), 9)].append((c, int(y)))
    reliability = [
        {
            "n": len(b),
            "confidence": float(np.mean([v[0] for v in b])),
            "accuracy": float(np.mean([v[1] for v in b])),
        }
        for b in bins
        if b
    ]
    metrics = summarise(rows)
    verify_ece(rows, metrics)
    ece = sum(b["n"] * abs(b["accuracy"] - b["confidence"]) for b in reliability) / len(rows)
    require(abs(metrics["ece"] - ece) < 1e-10, "ECE parity failed")
    maes = [r["mae"] for r in rows if "mae" in r]
    return dict(
        **metrics,
        reliability=reliability,
        correct=sum(map(int, ok)),
        auroc=auroc(ok, conf),
        score_mae=sum(maes) / len(maes) if maes else None,
    )


def typed(items, pred, expected=400, *, case_scores=None):
    require_cases(items, expected)
    require(set(pred) == {q.id for q in items}, "mismatched Typed Decisions IDs")
    rows = [typed_row(q, pred[q.id]) for q in items]

    cases = [q.case for q in items]
    if case_scores is not None:
        by_case = defaultdict(list)
        for q, r in zip(items, rows, strict=True):
            by_case[q.case].append(r["brier"])
        for case, values in by_case.items():
            case_scores[case] = {"family": "typed", "template": 0, "brier": sum(values) / len(values)}

    def breakdown(attr):
        groups = defaultdict(list)
        for q, r in zip(items, rows):
            groups[getattr(q, attr)].append(r)
        return {k: quality(v) for k, v in groups.items()}

    return dict(
        **quality(rows),
        cases=expected,
        reference_parity=True,
        scorer_revision=SCORER_REVISION,
        by_type=breakdown("qtype"),
        by_workflow=breakdown("family"),
        accuracy_ci=bootstrap_accuracy(rows, cases, resamples=10000, seed=1234),
    )


def groups(rows, pred, full=True, baseline=False):
    grouped = defaultdict(dict)
    expected = VIEWS if full else CROSS
    for r in rows:
        q, v = r["question"], r["view"]
        if v not in expected:
            continue
        g = grouped[q["case"]]
        require(v not in g, "duplicate view")
        value = pred.get(q["id"])
        # A missing response never reduces a denominator. A malformed distribution blocks release.
        if not baseline and value is not None:
            try:
                probability(value, 2)
            except (KeyError, TypeError, ValueError):
                value = None
        if value is None or (baseline and (not isinstance(value, (int, np.integer)) or value not in (0, 1))):
            action = None
            aligned = None
        else:
            idx = value if baseline else int(np.argmax(value))
            action = r["actions"][idx]
            aligned = None if baseline else [value[r["actions"].index(a)] for a in (0, 1)]
        g[v] = (action, action is not None and action == r["correct"], aligned)
        g["family"] = q["family"]
        g["template"] = r["template"]
    require(grouped, "no paired cases")
    result = {}
    for case, g in sorted(grouped.items()):
        require(set(g) == set(expected) | {"family", "template"}, f"incomplete group {case}")
        ok = {v: g[v][1] for v in expected}
        a = g["original"]
        stats = {
            "family": g["family"],
            "template": g["template"],
            "original": a[1],
            "edited": ok["reverse"],
            "pair": a[1] and ok["reverse"],
            "six": all(ok[v] for v in CROSS),
            "both_pass": ok["pass0"] and ok["pass1"],
            "both_fail": ok["fail0"] and ok["fail1"],
            "invalid": sum(g[v][0] is None for v in expected),
            "invalid_cross": sum(g[v][0] is None for v in CROSS),
        }
        if full:
            stats["same_pair"] = a[1] and ok["same"]
            for v in (*STABLE, "same", "hidden"):
                b = g[v]
                if v != "hidden":
                    stats[v + "_accuracy"] = b[1]
                    if b[0] is not None and a[0] is not None:
                        stats[v + "_flip"] = b[0] != a[0]
                if a[2] and b[2]:
                    stats[v + "_tv"] = sum(abs(x - y) for x, y in zip(a[2], b[2])) / 2
                    stats[v + "_confidence_delta"] = max(b[2]) - max(a[2])
        result[case] = stats
    return result


def aggregate(grouped):
    def stats(rows):
        metrics = {
            k: float(np.mean([r[k] for r in rows if k in r]))
            for k in sorted(set().union(*(set(r) for r in rows)))
            if k not in ("family", "template")
        }
        for key in ("invalid", "invalid_cross"):
            metrics[key] = sum(r[key] for r in rows)
        for v in (*STABLE, "same", "hidden"):
            metrics[v + "_aligned_n"] = sum(v + "_tv" in r for r in rows)
        metrics["conditional"] = metrics["pair"] / metrics["original"] if metrics["original"] else None
        return dict(n=len(rows), **metrics)

    rows = list(grouped.values())
    return dict(
        **stats(rows),
        by_family={
            f: stats([r for r in rows if r["family"] == f]) for f in sorted({r["family"] for r in rows})
        },
    )


def comparison(before, after, key, draws=10000):
    """Average paired differences over the same seeds before resampling whole groups."""
    require(len(before) == len(after) > 0, "unmatched seeds")
    ids = sorted(before[0])
    require(ids and all(sorted(g) == ids for g in before + after), "unmatched groups")
    require(
        all(
            (g[i]["family"], g[i]["template"]) == (before[0][i]["family"], before[0][i]["template"])
            for g in before + after
            for i in ids
        ),
        "unmatched group strata",
    )
    if any(key not in g[i] for g in before + after for i in ids):
        return {
            "mean": None,
            "ci": None,
            "per_seed": None,
            "template_ci": None,
            "seed_range": None,
            "reason": "incomplete aligned responses",
        }
    diffs = np.array([[float(b[i][key]) - float(a[i][key]) for i in ids] for a, b in zip(before, after)])
    by_seed = diffs.mean(1)
    # Sum binary differences before dividing. Repeated thirds can otherwise
    # move a gain of exactly 60/1200 across the five-point threshold.
    values = diffs.sum(0)
    n_seeds = len(before)
    rng = np.random.default_rng(1234)

    def interval(cluster):
        if cluster:
            # Prompts are shared across families, so draw the same templates for each family.
            prompts = sorted({r["template"] for r in before[0].values()})
            if len(prompts) < 2:
                return None
            index = rng.integers(len(prompts), size=(draws, len(prompts)))
            estimates = []
            for family in sorted({r["family"] for r in before[0].values()}):
                cells = [
                    [
                        x
                        for i, x in zip(ids, values)
                        if before[0][i]["template"] == t and before[0][i]["family"] == family
                    ]
                    for t in prompts
                ]
                if not all(cells):
                    return None
                estimates.append(
                    np.array([sum(c) for c in cells])[index].sum(1)
                    / np.array([len(c) for c in cells])[index].sum(1)
                )
            return np.quantile(np.mean(estimates, axis=0) / n_seeds, [0.025, 0.975]).tolist()
        sums, sizes = np.zeros(draws), np.zeros(draws)
        for family in sorted({r["family"] for r in before[0].values()}):
            cells = defaultdict(list)
            for i, x in zip(ids, values):
                r = before[0][i]
                if r["family"] == family:
                    cells[i].append(x)
            index = rng.integers(len(cells), size=(draws, len(cells)))
            sums += np.array([sum(c) for c in cells.values()])[index].sum(1)
            sizes += np.array([len(c) for c in cells.values()])[index].sum(1)
        return np.quantile(sums / (sizes * n_seeds), [0.025, 0.975]).tolist()

    return {
        "mean": float(values.sum() / diffs.size),
        "per_seed": by_seed.tolist(),
        "seed_range": [float(by_seed.min()), float(by_seed.max())],
        "ci": interval(False),
        "template_ci": interval(True),
        "groups": len(ids),
        "resamples": draws,
    }


# Independent uniform guesses on the two reversal decisions, and on all six crossed decisions.
CHANCE = {"pair": 0.25, "six": 1 / 64}


def above_chance(runs, key="pair", draws=10000):
    """Absolute score over matched runs, with whole groups resampled within family.

    Amendment of 20 December 2026: a gain only counts as rule following when the 25M score itself
    is above chance. A model that always gives one answer scores zero on pairs, so a gain over it
    can come from noise alone.
    """
    require(runs, "no runs")
    ids = sorted(runs[0])
    require(ids and all(sorted(r) == ids for r in runs), "unmatched groups")
    values = np.array([sum(float(r[i][key]) for r in runs) for i in ids])
    rng = np.random.default_rng(1234)
    sums, sizes = np.zeros(draws), np.zeros(draws)
    for family in sorted({runs[0][i]["family"] for i in ids}):
        cells = values[[runs[0][i]["family"] == family for i in ids]]
        index = rng.integers(len(cells), size=(draws, len(cells)))
        sums += cells[index].sum(1)
        sizes += len(cells)
    lo, hi = np.quantile(sums / (sizes * len(runs)), [0.025, 0.975]).tolist()
    return {
        "mean": float(values.sum() / (len(ids) * len(runs))),
        "ci": [lo, hi],
        "chance": CHANCE[key],
        "above": lo > CHANCE[key],
        "groups": len(ids),
        "runs": len(runs),
    }


def primary_supported(result):
    return result["mean"] >= 0.05 and result["ci"][0] > 0


def verdict(result, floor=None):
    lo, hi = result["ci"]
    if hi < 0:
        return "regression"
    if hi < 0.05:
        return "useful effect unsupported"
    if primary_supported(result):
        if floor is not None and not floor["above"]:
            return "gain without above-chance rule following"
        return (
            "at least five points supported"
            if lo >= 0.05
            else "positive gain with estimate at least five points"
        )
    return "inconclusive"


def evidence_use(effects, *, complete, valid_responses):
    """Descriptive safeguards for PRD §7. The primary statistical test stays separate."""
    if not complete:
        return {"status": "partial", "reasons": ["The planned study is incomplete."]}
    checks = {
        "six": "The all-six gain is uncertain or non-positive.",
        "pair-vs-no_state": "The pair score does not clearly beat the state-withheld control.",
        "six-vs-no_state": "The all-six score does not clearly beat the state-withheld control.",
        "pair-vs-no_definitions": "The pair score does not clearly beat the definition-withheld control.",
        "six-vs-no_definitions": "The all-six score does not clearly beat the definition-withheld control.",
    }
    reasons = []
    if not valid_responses:
        reasons.append("Invalid or missing responses affect an endpoint or a required evidence control.")
    if not primary_supported(effects["pair"]):
        reasons.append("The primary improvement criterion was not met.")
    if not effects.get("floor", {}).get("above"):
        reasons.append("The 25M pair score is not clearly above chance.")
    for name, reason in checks.items():
        interval = effects.get(name, {}).get("ci")
        if not interval or not interval[0] > 0:
            reasons.append(reason)
    return {"status": "withheld" if reasons else "consistent", "reasons": reasons}


def threshold(calibration, coverage=0.8):
    require(calibration and 0 < coverage <= 1, "missing calibration cases")
    return sorted(calibration, reverse=True)[math.ceil(len(calibration) * coverage) - 1]


def risk(values, cutoff):
    require(values, "empty risk sample")
    accepted = [ok for p, ok in values if p >= cutoff]
    return {
        "n": len(values),
        "coverage": len(accepted) / len(values),
        "rejection": 1 - len(accepted) / len(values),
        "error": 1 - sum(accepted) / len(accepted) if accepted and None not in accepted else None,
    }


def diagnostic(rows, pred, cutoff):
    buckets = defaultdict(list)
    for row in rows:
        q = row["question"]
        if pred.get(q["id"]) is None:
            buckets[row["view"]].append((-1.0, None if q["gold"] is None else False))
            continue
        p = probability(pred[q["id"]], len(q["options"]))
        buckets[row["view"]].append((max(p), None if q["gold"] is None else int(np.argmax(p)) == q["gold"]))
    return {
        key: dict(
            **risk(vals, cutoff),
            invalid=sum(p < 0 for p, _ in vals),
            curve=[risk(vals, t) for t in sorted({p for p, _ in vals if p >= 0})],
        )
        for key, vals in buckets.items()
    }

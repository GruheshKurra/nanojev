"""Temperature-scale each teacher on held-out gold, check Gate B-data, and average teachers into soft labels.

The gold questions are split in half: one half fits the temperature, the other half measures ECE.

Run: python -m legacy.data.calibrate --config legacy/configs/poc.yaml
"""

import argparse
import random

import numpy as np

from nanojev.config import artifact_dir, load_config, results_dir
from nanojev.format import Question
from nanojev.metrics import ece
from nanojev.utils import read_jsonl, write_json, write_jsonl

TEMPERATURES = np.exp(np.linspace(np.log(0.2), np.log(8.0), 121))


def softmax(log_probs, temperature):
    if len(log_probs) < 2 or not np.isfinite(log_probs).all() or not 0 < temperature < float("inf"):
        raise ValueError("invalid teacher scores")
    scaled = np.asarray(log_probs) / temperature
    scaled -= scaled.max()
    probs = np.exp(scaled)
    return probs / probs.sum()


def nll(rows, temperature):
    return float(np.mean([-np.log(softmax(lp, temperature)[gold] + 1e-12) for lp, gold in rows]))


def fit_temperature(rows):
    if not rows:
        raise ValueError("missing calibration rows")
    return float(min(TEMPERATURES, key=lambda t: nll(rows, t)))


def expected_error(rows, temperature):
    correct, confidence = [], []
    for log_probs, gold in rows:
        p = softmax(log_probs, temperature)
        correct.append(int(p.argmax()) == gold)
        confidence.append(float(p.max()))
    return ece(correct, confidence), float(np.mean(correct))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    decisions = artifact_dir(cfg, "decisions")
    recast = {r["id"]: Question.from_json(r) for r in read_jsonl(decisions / "recast.jsonl")}

    report, per_question = {}, {}
    for teacher in cfg["data"]["teachers"]:
        rows = read_jsonl(decisions / f"teacher_{teacher['name']}.jsonl")
        gold_rows = [(r["log_probs"], recast[r["id"]].gold) for r in rows if r["id"] in recast]
        minimum = 20 if cfg["run_name"] == "smoke" else 100
        if (
            len(gold_rows) < 2 * minimum
            or len({r["id"] for r in rows}) != len(rows)
            or any(gold is None or not 0 <= gold < len(lp) for lp, gold in gold_rows)
            or any(len(r["log_probs"]) != len(recast[r["id"]].options) for r in rows if r["id"] in recast)
        ):
            raise ValueError(f"need unique valid gold rows, at least {minimum} in each half")
        random.Random(cfg["seed"]).shuffle(gold_rows)
        half = len(gold_rows) // 2
        fit, held_out = gold_rows[:half], gold_rows[half:]
        temperature = fit_temperature(fit)
        before, accuracy = expected_error(held_out, 1.0)
        after, _ = expected_error(held_out, temperature)
        if not np.isfinite([temperature, before, after, accuracy]).all():
            raise ValueError("non-finite calibration")
        report[teacher["name"]] = {
            "fit_count": len(fit),
            "held_out_count": len(held_out),
            "temperature": temperature,
            "gold_questions": len(gold_rows),
            "held_out_accuracy": accuracy,
            "ece_before": before,
            "ece_after": after,
        }
        print(teacher["name"], report[teacher["name"]])
        for r in rows:
            per_question.setdefault(r["id"], []).append(softmax(r["log_probs"], temperature))

    soft = [{"id": qid, "target": np.mean(ps, axis=0).tolist()} for qid, ps in per_question.items()]
    write_jsonl(decisions / "soft_labels.jsonl", soft)
    limit = cfg["gates"]["teacher_ece_max"]
    passed = bool(report) and all(v["ece_after"] <= limit for v in report.values())
    write_json(
        results_dir(cfg) / "teacher_calibration.json",
        {"teachers": report, "ece_limit": limit, "passed": passed},
    )
    print(f"Gate B-data teacher ECE at most {limit}: {'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    main()

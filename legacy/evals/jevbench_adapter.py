"""JevBench adapter and local run on the public split. Follows docs/ADAPTERS.md in the JevBench repo.

A local run is a smoke test and my own estimate. It is not an official JevBench score, because the sealed items are
scored only by the maintainer. The numbers in jevbench_<name>.json are labelled that way.

Run: python -m legacy.evals.jevbench_adapter --config legacy/configs/poc.yaml --name general
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from legacy.evals.common import load_run
from nanojev.config import artifact_dir, load_config, results_dir
from nanojev.format import Option, Question
from nanojev.metrics import ece
from nanojev.predict import predict_probs
from nanojev.utils import read_jsonl, write_json

TIERS = ("easy", "hard", "original")


def task_to_question(task):
    question = task.question
    qtype, criteria = question["type"], question.get("criteria")
    options = []
    for label in task.labels:
        if qtype == "noul":
            key = {"yes": "true", "no": "false"}[label]
            description = (criteria or {}).get(key, "")
        elif qtype == "score":
            description = criteria[int(label)] if criteria else ""
        else:
            description = (criteria or {}).get(label, "")
        options.append(Option(label, description))
    state = (
        task.state
        if isinstance(task.state, str)
        else json.dumps(task.state, ensure_ascii=False, sort_keys=True)
    )
    return Question(
        id=task.id,
        family=task.family,
        source="jevbench",
        qtype=qtype,
        state=state,
        text=question["instructions"],
        options=options,
    )


class NanoJevAdapter:
    name = "nanojev_local"
    cost_basis = "self_hosted_gpu"
    price_input_per_m = None
    price_output_per_m = None

    def __init__(self, model, qtok, dev, label):
        self.model = model
        self.qtok = qtok
        self.dev = dev
        self.label = label

    def reserve_estimate(self, task):
        return 0.0

    def run(self, task):
        from jevbench.adapters.base import DecisionResult

        q = task_to_question(task)
        start = time.perf_counter()
        try:
            probs = predict_probs(self.model, self.qtok, [q], 1, self.dev)[0]
        except ValueError as error:
            return DecisionResult(adapter=self.name, ok=False, model=self.label, error=str(error)[:300])
        return DecisionResult(
            adapter=self.name,
            ok=True,
            probs={o.name: p for o, p in zip(q.options, probs)},
            probs_source="native",
            model=self.label,
            latency_s=time.perf_counter() - start,
            usage={"input_tokens": len(self.qtok.encode(q)["input_ids"]), "output_tokens": 0},
            request_body={"id": task.id},
            raw={"runtime": {"device": self.dev}},
        )


def tier_summary(tasks, records):
    if len({t.id for t in tasks}) != len(tasks):
        raise ValueError("duplicate JevBench task")
    failures = 0
    correct, confidence, chance = [], [], []
    for task, record in zip(tasks, records, strict=True):
        if record["task_id"] != task.id:
            raise ValueError("JevBench task order mismatch")
        if task.expected is None or task.provenance.get("exclude_reason"):
            continue
        chance.append(1.0 / len(task.labels))
        probs = record["probs"] if record["ok"] and record["valid"] else None
        if probs is None:
            # A failed answer counts as wrong, the same as in the JevBench runner.
            failures += 1
            correct.append(False)
            confidence.append(1.0 / len(task.labels))
            continue
        correct.append(bool(record["correct"]))
        confidence.append(max(probs.values()))
    if not correct:
        raise ValueError("empty labelled JevBench tier")
    accuracy = sum(correct) / len(correct)
    mean_chance = sum(chance) / len(chance)
    return {
        "n": len(correct),
        "public_items": len(tasks),
        "unmeasured_or_excluded": len(tasks) - len(correct),
        "failed_labelled_items": failures,
        "accuracy": accuracy,
        "chance": mean_chance,
        "chance_corrected": max(0.0, (accuracy - mean_chance) / (1 - mean_chance)),
        "ece": ece(correct, confidence),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    repo = Path(cfg["jevbench"]["repo"])

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    if git("rev-parse", "HEAD") != cfg["jevbench"]["ref"] or git(
        "status", "--porcelain", "--", "jevbench", "datasets/public"
    ):
        raise ValueError("JevBench code or public split differs from the pinned revision")
    sys.path.insert(0, str(repo))

    from jevbench.adapters.conformance import check_adapter
    from jevbench.budget import Ledger
    from jevbench.runner import Runner
    from jevbench.tasks import load_jsonl

    model, qtok, dev = load_run(cfg, args.name)
    adapter = NanoJevAdapter(model, qtok, dev, f"nanojev-{cfg['run_name']}-{args.name}")
    report = check_adapter(adapter)
    print(report.summary())
    if not report.ok:
        raise ValueError("JevBench conformance failed")

    result = {
        "model": args.name,
        "official": False,
        "note": "Public split only, my own summary. Sealed items are scored only by the JevBench maintainer.",
        "jevbench_ref": cfg["jevbench"]["ref"],
        "conformance_ok": report.ok,
        "tiers": {},
    }
    # The runner refuses to overwrite and refuses paths inside its own repo, so each run gets a fresh folder.
    out = artifact_dir(cfg, "jevbench", f"{args.name}-{int(time.time())}")
    for tier in TIERS:
        split = repo / "datasets" / "public" / f"{tier}.jsonl"
        tasks = list(load_jsonl(str(split)))
        if not tasks or any(t.split != "public" for t in tasks) or len(tasks) != len(read_jsonl(split)):
            raise ValueError(f"incomplete public tier {tier}")
        # Dummy per-request reservations are separate from real GPU rental costs.
        runner = Runner(
            adapter, Ledger(str(out / f"{tier}-ledger.jsonl"), cap_usd=10.0), raw_dir=str(out / f"{tier}-raw")
        )
        runner.run_all(tasks, results_path=str(out / f"{tier}-results.jsonl"))
        result["tiers"][tier] = tier_summary(tasks, read_jsonl(out / f"{tier}-results.jsonl"))
        print(tier, result["tiers"][tier])
    result["runner_output"] = str(out)
    write_json(results_dir(cfg) / f"jevbench_{args.name}.json", result)


if __name__ == "__main__":
    main()

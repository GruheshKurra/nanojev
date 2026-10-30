"""JevBench adapter and local run on the public split. Follows docs/ADAPTERS.md in the JevBench repo.

A local run is a smoke test and my own estimate. It is not an official JevBench score, because the sealed items are
scored only by the maintainer. The numbers in jevbench_<name>.json are labelled that way.

Run: python -m evals.jevbench_adapter --config configs/poc.yaml --name general
"""

import argparse
import json
import sys
import time
from pathlib import Path

from evals.common import load_run
from nanojev.config import artifact_dir, load_config, results_dir
from nanojev.format import Option, Question
from nanojev.metrics import ece
from nanojev.predict import predict_probs
from nanojev.utils import write_json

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
    state = task.state if isinstance(task.state, str) else json.dumps(task.state, ensure_ascii=False, sort_keys=True)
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


def tier_summary(tasks, adapter):
    correct, confidence, chance = [], [], []
    for task in tasks:
        if task.expected is None:
            continue
        chance.append(1.0 / len(task.labels))
        probs = adapter.run(task).probs
        if probs is None:
            # A failed answer counts as wrong, the same as in the JevBench runner.
            correct.append(False)
            confidence.append(1.0 / len(task.labels))
            continue
        # JevBench breaks ties towards the lexicographically smallest label.
        predicted = max(sorted(probs), key=lambda label: probs[label])
        correct.append(predicted == str(task.expected))
        confidence.append(max(probs.values()))
    accuracy = sum(correct) / len(correct)
    mean_chance = sum(chance) / len(chance)
    return {
        "n": len(correct),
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
    sys.path.insert(0, str(repo))

    from jevbench.adapters.conformance import check_adapter
    from jevbench.budget import Ledger
    from jevbench.runner import Runner
    from jevbench.tasks import load_jsonl

    model, qtok, dev = load_run(cfg, args.name)
    adapter = NanoJevAdapter(model, qtok, dev, f"nanojev-{cfg['run_name']}-{args.name}")
    report = check_adapter(adapter)
    print(report.summary())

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
        tasks = load_jsonl(str(repo / "datasets" / "public" / f"{tier}.jsonl"))
        # No money is spent. With null prices the runner keeps its 0.02 USD reservation per call, so the cap has to
        # cover every item or the run stops early: 111 items in the largest tier is 2.22 USD.
        runner = Runner(adapter, Ledger(str(out / f"{tier}-ledger.jsonl"), cap_usd=10.0), raw_dir=str(out / f"{tier}-raw"))
        runner.run_all(tasks, results_path=str(out / f"{tier}-results.jsonl"))
        result["tiers"][tier] = tier_summary(tasks, adapter)
        print(tier, result["tiers"][tier])
    result["runner_output"] = str(out)
    write_json(results_dir(cfg) / f"jevbench_{args.name}.json", result)


if __name__ == "__main__":
    main()

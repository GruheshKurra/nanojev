"""Merge recast data, synthetic data and teacher labels into train, val and held-out-family files.

Questions with a contamination hit are dropped here, and data.contamination then checks the final files.

Run: python -m legacy.data.build_train --config legacy/configs/poc.yaml
"""

import argparse
import collections
import random

from legacy.data.contamination import evaluation_ngrams, find_hits
from nanojev.config import artifact_dir, load_config, results_dir
from nanojev.utils import read_jsonl, write_json, write_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    d = cfg["data"]
    decisions = artifact_dir(cfg, "decisions")

    soft = {r["id"]: r["target"] for r in read_jsonl(decisions / "soft_labels.jsonl")}
    rows = read_jsonl(decisions / "recast.jsonl")
    # Recast questions the teacher labelled are the calibration sample. Their gold labels shaped the teacher's
    # temperature, so they may train the student but must not validate it.
    calibration_cases = {r["case"] for r in rows if r["id"] in soft}
    for row in rows:
        # Recast rows keep their gold label and gain the teacher's soft label where one exists.
        if row["id"] in soft and row["target"] is None:
            row["target"] = soft[row["id"]]
    synthetic = read_jsonl(decisions / "synthetic.jsonl")
    labelled = [r for r in synthetic if r["id"] in soft]
    for row in labelled:
        row["target"] = soft[row["id"]]
    rows.extend(labelled)

    hits = set(find_hits(rows, evaluation_ngrams(cfg)))
    rows = [r for r in rows if r["id"] not in hits]

    holdout_families = set(d["holdout_families"])
    holdout = [r for r in rows if r["family"] in holdout_families]
    rest = [r for r in rows if r["family"] not in holdout_families]
    all_cases = {r["case"] for r in rest}
    cases = sorted(all_cases - calibration_cases)
    random.Random(cfg["seed"]).shuffle(cases)
    val_cases = set(cases[: int(len(all_cases) * d["val_fraction"])])
    train = [r for r in rest if r["case"] not in val_cases]
    val = [r for r in rest if r["case"] in val_cases]
    random.Random(cfg["seed"]).shuffle(train)

    for name, part in (("train", train), ("val", val), ("holdout", holdout)):
        write_jsonl(decisions / f"{name}.jsonl", part)

    stats = {
        "train": len(train),
        "val": len(val),
        "holdout": len(holdout),
        "dropped_for_contamination": len(hits),
        "train_by_type": collections.Counter(r["qtype"] for r in train),
        "train_by_source": collections.Counter(r["source"] for r in train),
        "train_families": len({r["family"] for r in train}),
        "holdout_families": sorted(holdout_families),
    }
    write_json(results_dir(cfg) / "decision_data.json", stats)
    print(stats)


if __name__ == "__main__":
    main()

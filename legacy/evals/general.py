"""Held-out general tasks: BANKING77 with all 77 labels, and PhishNChips core. Neither is used in training.

Run: python -m legacy.evals.general --config legacy/configs/poc.yaml --name general
"""

import argparse

from datasets import load_dataset
from tqdm import tqdm

from legacy.evals.common import load_run
from nanojev.config import load_config, results_dir
from nanojev.format import Option, Question
from nanojev.metrics import auroc, ece, score_one, summarise
from nanojev.predict import predict_probs
from nanojev.utils import write_json


def banking77():
    data = load_dataset("PolyAI/banking77", split="test")
    names = data.features["label"].names
    options = [Option(n.replace("_", " ")) for n in names]
    return [
        Question(
            id=f"banking77-{i}",
            family="banking77",
            source="banking77",
            qtype="choice",
            state=row["text"],
            text="Which intent matches this customer message?",
            options=options,
            gold=row["label"],
        )
        for i, row in enumerate(tqdm(data, desc="banking77"))
    ]


def phishnchips():
    data = load_dataset("AreLit/PhishNChips", "emails", split="core")
    options = [Option("no"), Option("yes")]
    return [
        Question(
            id=f"phishnchips-{i}",
            family="phishnchips",
            source="phishnchips",
            qtype="noul",
            state=row["email_content"],
            text="Is this email a phishing or scam attempt?",
            options=options,
            gold=int(row["phish_label"]),
        )
        for i, row in enumerate(tqdm(data, desc="phishnchips"))
    ]


def score_set(model, qtok, questions, batch_size, dev):
    probs = predict_probs(model, qtok, questions, batch_size, dev)
    rows = [score_one(p, q.effective_target()) for p, q in zip(probs, questions)]
    result = summarise(rows)
    result["ece_top_label"] = ece([r["correct"] for r in rows], [r["confidence"] for r in rows])
    if questions[0].qtype == "noul":
        result["auroc"] = auroc([q.gold for q in questions], [p[1] for p in probs])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    model, qtok, dev = load_run(cfg, args.name)
    batch_size = cfg["decision"]["eval_batch_size"]
    result = {
        "model": args.name,
        "banking77": score_set(model, qtok, banking77(), batch_size, dev),
        "phishnchips": score_set(model, qtok, phishnchips(), batch_size, dev),
    }
    write_json(results_dir(cfg) / f"general_{args.name}.json", result)
    print(result)


if __name__ == "__main__":
    main()

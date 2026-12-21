"""13-gram overlap check between training text and every evaluation set (PRD C5).

Words are lowercased and split on non-alphanumerics, so punctuation changes do not hide a copy.
"""

import argparse
import re
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

from nanojev.config import artifact_dir, load_config, results_dir
from nanojev.format import state_to_text
from nanojev.scoring import SCORER_REVISION
from nanojev.utils import read_jsonl, write_json

WORD = re.compile(r"[a-z0-9]+")
N = 13


def ngrams(text, n=N):
    words = WORD.findall(text.lower())
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def question_text(row):
    parts = [row["state"], row["text"]]
    parts.extend(f"{o['name']} {o['description']}" for o in row["options"])
    return " ".join(parts)


def evaluation_texts(cfg):
    """Every eval set's inputs. Sealed JevBench items are not available, so they cannot be checked."""
    for split in ("train", "test"):
        source = load_dataset("LocalLLaMA/typed-decisions", "all", split=split, revision=SCORER_REVISION)
        if not len(source):
            raise ValueError(f"empty typed-decisions {split}")
        for row in source:
            yield row["state"]
            yield row["questions"]
    for tier in ("easy", "hard", "original"):
        path = Path(cfg["jevbench"]["repo"], "datasets", "public", tier + ".jsonl")
        tasks = read_jsonl(path)
        if not tasks:
            raise ValueError(f"empty JevBench tier {path}")
        for task in tasks:
            yield state_to_text(task["state"])
            yield task["question"]["instructions"]
    for source, key in [
        (load_dataset("PolyAI/banking77", split="test"), "text"),
        (load_dataset("AreLit/PhishNChips", "emails", split="core"), "email_content"),
    ]:
        if not len(source):
            raise ValueError(f"empty evaluation source {key}")
        for row in source:
            yield row[key]


def evaluation_ngrams(cfg):
    grams = set()
    for text in tqdm(evaluation_texts(cfg), desc="eval 13-grams"):
        words = WORD.findall(text.lower())
        if not words:
            raise ValueError("empty evaluation input")
        grams.add(" ".join(words))
        grams |= ngrams(text)
    return grams


def find_hits(rows, grams):
    """Ids of training rows that share at least one 13-gram with an eval set."""
    return [
        row["id"]
        for row in tqdm(rows, desc="contamination")
        if " ".join(WORD.findall(row["state"].lower())) in grams or ngrams(question_text(row)) & grams
    ]


def main():
    parser = argparse.ArgumentParser(description="Check the final training set. Exits 1 on any hit.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    grams = evaluation_ngrams(cfg)
    decisions = artifact_dir(cfg, "decisions")
    report = {
        "eval_spans_and_exact": len(grams),
        "coverage": [
            "typed-decisions train/test",
            "JevBench easy/hard/original",
            "banking77 test",
            "PhishNChips core",
        ],
        "sealed_items_checked": False,
    }
    total = 0
    for name in ("train", "val", "holdout"):
        rows = read_jsonl(decisions / f"{name}.jsonl")
        if not rows or not grams:
            raise ValueError(f"empty required partition {name}")
        hits = find_hits(rows, grams)
        report[name] = {"rows": len(rows), "hits": len(hits), "examples": hits[:5]}
        total += len(hits)
    report["total_hits"] = total
    report["passed"] = total == 0
    write_json(results_dir(cfg) / "contamination.json", report)
    print(report)
    raise SystemExit(0 if total == 0 else 1)


if __name__ == "__main__":
    main()

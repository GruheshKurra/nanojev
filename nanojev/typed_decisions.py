"""Loader for LocalLLaMA/typed-decisions. Each row is one state with five typed questions."""

import json
import math

from datasets import load_dataset

from nanojev.format import gold_to_target, question_from_schema


def parse_rows(rows):
    questions = []
    for row in rows:
        schemas, gold = json.loads(row["questions"]), json.loads(row["gold"])
        state = json.loads(row["state"])
        if len(schemas) != 5 or schemas.keys() != gold.keys() or not state:
            raise ValueError(f"invalid case {row['id']}")
        for name, schema in schemas.items():
            q = question_from_schema(
                f"{row['id']}/{name}", row["workflow"], "typed-decisions", state, schema, case=row["id"]
            )
            q.reference_gold = gold[name]
            probabilities = gold[name]["probabilities"]
            q.target = gold_to_target(q, probabilities)
            rename = {"true": "yes", "false": "no"} if q.qtype == "noul" else {}
            q.gold_order = [rename.get(k, k) for k in probabilities]
            if (
                gold[name]["type"] != q.qtype
                or len(q.options) < 2
                or sorted(q.gold_order) != sorted(o.name for o in q.options)
                or any(not math.isfinite(p) or p < 0 or p > 1 for p in q.target)
                or abs(sum(q.target) - 1) > 1e-4
            ):
                raise ValueError(f"invalid target {q.id}")
            questions.append(q)
    return questions


def load_typed_decisions(split, revision=None):
    return parse_rows(load_dataset("LocalLLaMA/typed-decisions", "all", split=split, revision=revision))


def split_by_case(questions, val_fraction, seed):
    """Train/val split where all questions from one state stay on one side."""
    import random

    cases = sorted({q.case for q in questions})
    random.Random(seed).shuffle(cases)
    val_cases = set(cases[: int(len(cases) * val_fraction)])
    return [q for q in questions if q.case not in val_cases], [q for q in questions if q.case in val_cases]

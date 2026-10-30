"""Loader for LocalLLaMA/typed-decisions. Each row is one state with five typed questions."""

import json

from datasets import load_dataset

from nanojev.format import gold_to_target, question_from_schema


def load_typed_decisions(split):
    questions = []
    for row in load_dataset("LocalLLaMA/typed-decisions", "all", split=split):
        schemas, gold = json.loads(row["questions"]), json.loads(row["gold"])
        state = json.loads(row["state"])
        for name, schema in schemas.items():
            q = question_from_schema(
                f"{row['id']}/{name}", row["workflow"], "typed-decisions", state, schema, case=row["id"]
            )
            q.target = gold_to_target(q, gold[name]["probabilities"])
            questions.append(q)
    return questions


def split_by_case(questions, val_fraction, seed):
    """Train/val split where all questions from one state stay on one side."""
    import random

    cases = sorted({q.case for q in questions})
    random.Random(seed).shuffle(cases)
    val_cases = set(cases[: int(len(cases) * val_fraction)])
    return [q for q in questions if q.case not in val_cases], [q for q in questions if q.case in val_cases]

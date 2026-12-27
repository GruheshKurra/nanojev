"""Inference: batched probabilities for questions, and the Jev-style `decide` call."""

import torch

from nanojev.format import TYPE_IDS, QuestionTokenizer, collate, question_from_schema
from nanojev.utils import autocast


@torch.no_grad()
def predict_logits(model, qtok, questions, batch_size, dev, *, allow_failures=False):
    """Raw logits per question, in input order. Sorting by length keeps padding low."""
    if not questions or batch_size <= 0:
        raise ValueError("empty questions or invalid batch size")
    model.eval()
    encoded = sorted(range(len(questions)), key=lambda i: len(questions[i].state) + len(questions[i].text))
    out = [None] * len(questions)
    for start in range(0, len(encoded), batch_size):
        index = encoded[start : start + batch_size]
        batch = collate([questions[i] for i in index], qtok)
        with autocast(dev):
            logits = model(
                batch["input_ids"].to(dev),
                batch["attention_mask"].to(dev),
                batch["opt_pos"].to(dev),
                batch["opt_mask"].to(dev),
            )
        for row, i in enumerate(index):
            out[i] = logits[row, : len(questions[i].options)].cpu()
            if not torch.isfinite(out[i]).all():
                if not allow_failures:
                    raise ValueError("non-finite prediction")
                out[i] = None
    return out


@torch.no_grad()
def predict_probs(model, qtok, questions, batch_size, dev):
    """Temperature-scaled probabilities per question, in input order, as plain lists."""
    probs = []
    for q, logits in zip(questions, predict_logits(model, qtok, questions, batch_size, dev)):
        temperature = float(model.temperature[TYPE_IDS[q.qtype]])
        if not 0 < temperature < float("inf"):
            raise ValueError("invalid temperature")
        probs.append(torch.softmax(logits / temperature, dim=-1).tolist())
    return probs


def _confidence(p):
    # Same formula the typed-decisions gold uses: 0 at uniform, 1 when all mass is on one option.
    chance = 1.0 / len(p)
    return (max(p) - chance) / (1.0 - chance)


def validate_request(state, questions):
    def valid(s):
        return isinstance(s, str) and bool(s.strip())

    if (
        not (valid(state) or isinstance(state, dict) and state)
        or not isinstance(questions, dict)
        or not questions
    ):
        raise ValueError("provide a state and named questions")
    for name, schema in questions.items():
        if not valid(name) or not isinstance(schema, dict) or not valid(schema.get("instructions")):
            raise ValueError("invalid question")
        t, c = schema.get("type"), schema.get("criteria")
        if t == "noul" and c is None:
            continue
        if t == "score":
            if (
                not isinstance(c, list)
                or len(c) < 2
                or not all(map(valid, c))
                or len({k.strip().casefold() for k in c}) != len(c)
            ):
                raise ValueError("expected distinct ordered criteria")
        elif t in ("choice", "noul") and isinstance(c, dict):
            if (
                len(c) < 2
                or not all(map(valid, c))
                or not all(map(valid, c.values()))
                or len({k.strip().casefold() for k in c}) != len(c)
                or (t == "noul" and set(c) != {"true", "false"})
            ):
                raise ValueError("invalid or duplicate labels")
        else:
            raise ValueError("invalid question type or criteria")


def decide(model, tokenizer, state, questions, max_len=512, dev="cpu", threshold=None, *, qtok=None):
    """state plus {name: {type, instructions, criteria}} returns one typed answer per question."""
    validate_request(state, questions)
    if threshold is not None and not 0 <= threshold <= 1:
        raise ValueError("invalid threshold")
    if qtok is None:
        qtok = QuestionTokenizer(tokenizer, max_len, strict=True)
    elif qtok.tokenizer is not tokenizer or not qtok.strict or qtok.max_len != max_len:
        raise ValueError("incompatible request tokenizer")
    built = [
        question_from_schema(name, "request", "request", state, schema) for name, schema in questions.items()
    ]
    answers = {}
    for q, logits in zip(built, predict_logits(model, qtok, built, len(built), dev), strict=True):
        t = float(model.temperature[TYPE_IDS[q.qtype]])
        if not 0 < t < float("inf"):
            raise ValueError("invalid temperature")
        p = torch.softmax(logits / t, -1).tolist()
        answer = {
            "type": q.qtype,
            "probabilities": {o.name: v for o, v in zip(q.options, p)},
            "confidence": _confidence(p),
            "raw_probabilities": dict(zip([o.name for o in q.options], torch.softmax(logits, -1).tolist())),
            "abstain": threshold is not None and max(p) < threshold,
            "marker_positions": qtok.encode(q)["opt_pos"],
        }
        if q.qtype == "noul":
            answer["noul"] = p[1]
        elif q.qtype == "choice":
            answer["choice"] = q.options[p.index(max(p))].name
        else:
            answer["score"] = sum(i * v for i, v in enumerate(p))
        answers[q.id] = answer
    return answers

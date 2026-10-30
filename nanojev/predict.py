"""Inference: batched probabilities for questions, and the Jev-style `decide` call."""

import torch

from nanojev.format import TYPE_IDS, QuestionTokenizer, collate, question_from_schema
from nanojev.utils import autocast


@torch.no_grad()
def predict_logits(model, qtok, questions, batch_size, dev):
    """Raw logits per question, in input order. Sorting by length keeps padding low."""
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
    return out


@torch.no_grad()
def predict_probs(model, qtok, questions, batch_size, dev):
    """Temperature-scaled probabilities per question, in input order, as plain lists."""
    probs = []
    for q, logits in zip(questions, predict_logits(model, qtok, questions, batch_size, dev)):
        temperature = float(model.temperature[TYPE_IDS[q.qtype]])
        probs.append(torch.softmax(logits / temperature, dim=-1).tolist())
    return probs


def _confidence(p):
    # Same formula the typed-decisions gold uses: 0 at uniform, 1 when all mass is on one option.
    chance = 1.0 / len(p)
    return (max(p) - chance) / (1.0 - chance)


def decide(model, tokenizer, state, questions, max_len=1024, dev="cpu"):
    """state plus {name: {type, instructions, criteria}} returns one typed answer per question."""
    qtok = QuestionTokenizer(tokenizer, max_len)
    built = [question_from_schema(name, "request", "request", state, schema) for name, schema in questions.items()]
    answers = {}
    for q, p in zip(built, predict_probs(model, qtok, built, len(built), dev)):
        answer = {
            "type": q.qtype,
            "probabilities": {o.name: v for o, v in zip(q.options, p)},
            "confidence": _confidence(p),
        }
        if q.qtype == "noul":
            answer["noul"] = p[1]
        elif q.qtype == "choice":
            answer["choice"] = q.options[p.index(max(p))].name
        else:
            answer["score"] = sum(i * v for i, v in enumerate(p))
        answers[q.id] = answer
    return answers

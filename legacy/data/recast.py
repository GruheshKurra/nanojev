"""Recast permissive public datasets as typed questions.

Each recaster takes a row limit and an rng and returns Question objects. The instruction wording varies so the
model cannot learn one fixed schema per source.

Run: python -m legacy.data.recast --config legacy/configs/poc.yaml
"""

import argparse
import random

from datasets import load_dataset
from tqdm import tqdm

from nanojev.config import artifact_dir, load_config
from nanojev.format import Option, Question
from nanojev.utils import write_jsonl


def _rows(name, config, split, limit, seed):
    data = load_dataset(name, config, split=split).shuffle(seed=seed)
    return data, data.select(range(min(limit, len(data))))


def _question(i, family, source, qtype, state, text, options, gold=None, target=None, part=None):
    case = f"{source}-{i}"
    return Question(
        id=f"{case}/{qtype}" if part is None else f"{case}/{part}-{qtype}",
        family=family,
        source=source,
        qtype=qtype,
        state=state,
        text=text,
        options=options,
        gold=gold,
        target=target,
        case=case,
    )


def commonsense(limit, rng):
    _, rows = _rows("tau/commonsense_qa", None, "train", limit, rng.randrange(10**6))
    out = []
    for i, row in enumerate(tqdm(rows, desc="commonsense_qa")):
        labels, texts = row["choices"]["label"], row["choices"]["text"]
        options = [Option(t) for t in texts]
        text = rng.choice(["Which answer fits best?", "Pick the most sensible answer.", "What is the best answer?"])
        out.append(
            _question(i, "commonsense", "commonsense_qa", "choice", row["question"], text, options, labels.index(row["answerKey"]))
        )
    return out


def snli(limit, rng):
    _, rows = _rows("stanfordnlp/snli", None, "train", limit * 2, rng.randrange(10**6))
    names = [
        Option("entailment", "The hypothesis must be true given the premise."),
        Option("neutral", "The premise does not settle the hypothesis."),
        Option("contradiction", "The hypothesis cannot be true given the premise."),
    ]
    # One case per premise, so its hypotheses cannot land on both sides of the train and validation split.
    out, cases, parts = [], {}, {}
    for row in tqdm(rows, desc="snli"):
        if row["label"] < 0 or len(out) >= limit:
            continue
        i = cases.setdefault(row["premise"], len(cases))
        part = parts[i] = parts.get(i, -1) + 1
        state = f"Premise: {row['premise']}\nHypothesis: {row['hypothesis']}"
        if rng.random() < 0.5:
            text = "How does the hypothesis relate to the premise?"
            out.append(_question(i, "nli", "snli", "choice", state, text, names, row["label"], part=part))
        else:
            options = [Option("no", "It does not follow."), Option("yes", "It follows.")]
            text = "Does the hypothesis follow from the premise?"
            out.append(_question(i, "nli", "snli", "noul", state, text, options, int(row["label"] == 0), part=part))
    return out


def boolq(limit, rng):
    _, rows = _rows("google/boolq", None, "train", limit, rng.randrange(10**6))
    out = []
    for i, row in enumerate(tqdm(rows, desc="boolq")):
        options = [Option("no"), Option("yes")]
        out.append(_question(i, "reading", "boolq", "noul", row["passage"], row["question"], options, int(row["answer"])))
    return out


def clinc(limit, rng):
    data, rows = _rows("clinc/clinc_oos", "plus", "train", limit, rng.randrange(10**6))
    names = data.features["intent"].names
    out = []
    for i, row in enumerate(tqdm(rows, desc="clinc_oos")):
        # A random label set each time, so the model has to read the options instead of memorising 151 labels.
        others = rng.sample([n for j, n in enumerate(names) if j != row["intent"]], rng.randint(4, 15))
        labels = others + [names[row["intent"]]]
        rng.shuffle(labels)
        options = [Option(n.replace("_", " ")) for n in labels]
        text = rng.choice(["What does the user want?", "Which intent matches this message?", "Route this request."])
        out.append(_question(i, "intent", "clinc_oos", "choice", row["text"], text, options, labels.index(names[row["intent"]])))
    return out


def go_emotions(limit, rng):
    data, rows = _rows("google-research-datasets/go_emotions", "simplified", "train", limit * 2, rng.randrange(10**6))
    names = data.features["labels"].feature.names
    out = []
    for i, row in enumerate(tqdm(rows, desc="go_emotions")):
        if len(row["labels"]) != 1 or len(out) >= limit:
            continue
        gold = names[row["labels"][0]]
        labels = rng.sample([n for n in names if n != gold], rng.randint(3, 9)) + [gold]
        rng.shuffle(labels)
        options = [Option(n) for n in labels]
        out.append(_question(i, "emotion", "go_emotions", "choice", row["text"], "Which emotion does this comment express?", options, labels.index(gold)))
    return out


def civil_comments(limit, rng):
    """Toxicity is the fraction of raters who marked a comment, so it gives soft targets directly."""
    _, rows = _rows("google/civil_comments", None, "train", limit, rng.randrange(10**6))
    levels = [
        Option("0", "Not toxic at all."),
        Option("1", "Mildly rude."),
        Option("2", "Clearly toxic."),
        Option("3", "Severely toxic."),
    ]
    cuts = [0.2, 0.5, 0.8]
    out = []
    for i, row in enumerate(tqdm(rows, desc="civil_comments")):
        toxicity = float(row["toxicity"])
        if rng.random() < 0.5:
            options = [Option("no", "Most people would not find this toxic."), Option("yes", "Most people would find this toxic.")]
            out.append(
                _question(i, "toxicity", "civil_comments", "noul", row["text"], "Is this comment toxic?", options, target=[1 - toxicity, toxicity])
            )
        else:
            gold = sum(toxicity >= c for c in cuts)
            out.append(_question(i, "toxicity", "civil_comments", "score", row["text"], "How toxic is this comment?", levels, gold=gold))
    return out


RECASTERS = {
    "commonsense_qa": commonsense,
    "snli": snli,
    "boolq": boolq,
    "clinc_oos": clinc,
    "go_emotions": go_emotions,
    "civil_comments": civil_comments,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    rng = random.Random(cfg["seed"])
    questions = []
    for name, limit in cfg["data"]["recast_limits"].items():
        made = RECASTERS[name](limit, rng)
        print(f"{name}: {len(made)} questions")
        questions.extend(made)
    path = artifact_dir(cfg, "decisions") / "recast.jsonl"
    write_jsonl(path, [q.to_json() for q in questions])
    print(f"wrote {len(questions)} questions to {path}")


if __name__ == "__main__":
    main()

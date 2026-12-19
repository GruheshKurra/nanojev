"""Candidate ranking controls. Only hit rates are meaningful for these scores."""

import json
import re
from collections import defaultdict

import numpy as np
from scipy.sparse import hstack, vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from mini.data import inputs, training_rules
from mini.protocol import require
from nanojev.scoring import tie_order
from nanojev.utils import write_json


def overlap(text, option):
    a, b = (set(re.findall(r"\w+", s.lower())) for s in (text, option))
    return len(a & b) / max(1, len(b))


def features(items):
    for q in items:
        for o in q.options:
            text = o.text()
            yield (
                f"{q.state} question {q.text} option {text}",
                [overlap(q.state, text), overlap(q.text, text)],
            )


def design(items, vectorizer, fit=False):
    texts, extra = zip(*features(items))
    transform = vectorizer.fit_transform if fit else vectorizer.transform
    return hstack([transform(texts), np.asarray(extra)], format="csr")


def fractional(items):
    p = np.array([v for q in items for v in q.target])
    k = np.array([len(q.options) for q in items for _ in q.options])
    return np.r_[p / k, (1 - p) / k]


def choices(items, scores):
    require(np.isfinite(scores).all(), "invalid baseline scores")
    offset = 0
    for q in items:
        k = len(q.options)
        yield max(tie_order(q), key=lambda i: scores[offset + i])
        offset += k
    require(offset == len(scores), "candidate count mismatch")


def hits(items, indices):
    results = []
    for q, i in zip(items, indices, strict=True):
        if q.gold is not None:
            results.append(i == q.gold)
        elif q.target:
            names = [o.name for o in q.options]
            results.append(names[i] == max(q.gold_order, key=lambda name: q.target[names.index(name)]))
    require(results, "no labelled cases")
    return sum(results) / len(results)


def fit(path, prepared):
    train, val = inputs(prepared, "fit") + training_rules(prepared), inputs(prepared, "val")
    tf = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, min_df=2)
    x = design(train, tf, True)
    xv = design(val, tf)
    y = np.r_[np.ones(x.shape[0]), np.zeros(x.shape[0])]
    weights = fractional(train)
    priors = defaultdict(float)
    for q in train:
        for i, p in enumerate(q.target):
            priors[f"{q.qtype}/{len(q.options)}/{i}"] += p
    trials = []
    best = -1.0
    both = vstack([x, x], format="csr")
    for c in (0.1, 1.0, 10.0):
        clf = LogisticRegression(C=c, solver="liblinear", max_iter=500, random_state=1234)
        clf.fit(both, y, sample_weight=weights)
        require(clf.n_iter_.max() < 500, "logistic regression did not converge")
        acc = hits(val, choices(val, clf.decision_function(xv)))
        trials.append({"C": c, "val_accuracy": acc})
        if acc > best:
            best = acc
            frozen = {"C": c, "coef": clf.coef_[0].tolist(), "bias": clf.intercept_.item()}
    write_json(
        path / "controls.json",
        dict(
            **frozen,
            priors=dict(priors),
            trials=trials,
            vocabulary={k: int(v) for k, v in tf.vocabulary_.items()},
            idf=tf.idf_.tolist(),
        ),
    )


def rank(path, items):
    frozen = json.loads((path / "controls.json").read_text())
    tf = TfidfVectorizer(ngram_range=(1, 2), vocabulary=frozen["vocabulary"])
    tf.idf_ = np.asarray(frozen["idf"])
    x = design(items, tf)
    scores = x @ np.asarray(frozen["coef"]) + frozen["bias"]
    priors = [
        frozen["priors"].get(f"{q.qtype}/{len(q.options)}/{j}", 0.0)
        for q in items
        for j in range(len(q.options))
    ]
    return {
        "constant": [0] * len(items),  # always select the first displayed candidate
        "prior": list(choices(items, priors)),
        "lexical": list(choices(items, [sum(v) for _, v in features(items)])),
        "tfidf": list(choices(items, scores)),
    }


def controls(path, items):
    return {k: hits(items, idx) for k, idx in rank(path, items).items()}


def refund_fixture():
    # A shortcut that sees only the limit. All six decisions share the same two policies.
    guesses = [limit == 100 for amount in (75, 25, 125) for limit in (50, 100)]
    correct = [amount < limit for amount in (75, 25, 125) for limit in (50, 100)]
    return {"reversal": guesses[:2] == correct[:2], "all_six": guesses == correct}

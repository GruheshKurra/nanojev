import json
from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from finetune import TYPED, score, split
from nanojev.typed_decisions import load_typed_decisions

data = split(load_typed_decisions("train", TYPED))


def key(q):
    return q.family, q.id.split("/")[1]


groups = defaultdict(list)
for q in data["train"]:
    groups[key(q)].append(q)
for qs in groups.values():
    assert len({tuple(o.name for o in q.options) for q in qs}) == 1, "option order differs within a question"
for q in data["val"]:
    assert [o.name for o in q.options] == [o.name for o in groups[key(q)][0].options]

prior = {}
for k, qs in groups.items():
    total = np.sum([q.target for q in qs], axis=0)
    prior[k] = total / total.sum()

# TF-IDF of the case text and question, then one soft-label logistic regression per question:
# each training row appears once per option, weighted by the teacher's probability for it.
# Settings are fixed defaults, not tuned.
vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=50_000)
vectorizer.fit([q.state + " " + q.text for q in data["train"]])
models = {}
for k, qs in groups.items():
    n = len(qs[0].options)
    x = vectorizer.transform([q.state + " " + q.text for q in qs for _ in range(n)])
    y = [i for _ in qs for i in range(n)]
    w = [q.target[i] for q in qs for i in range(n)]
    models[k] = LogisticRegression(C=1.0, max_iter=2000).fit(x, y, sample_weight=w)


def tfidf(q):
    model = models[key(q)]
    p = np.zeros(len(q.options))
    p[model.classes_] = model.predict_proba(vectorizer.transform([q.state + " " + q.text]))[0]
    return p.tolist()


results = {}
for name, probs in [
    ("uniform", [[1 / len(q.options)] * len(q.options) for q in data["val"]]),
    ("prior", [prior[key(q)].tolist() for q in data["val"]]),
    ("tfidf", [tfidf(q) for q in data["val"]]),
]:
    s = score(probs, data["val"])
    results[name] = probs
    print(f"{name}: accuracy {s['accuracy']:.3f}, KL {s['kl_from_gold']:.3f}, Brier {s['brier']:.3f}, ECE {s['ece']:.3f}")

for name, probs in results.items():
    rows = [{"id": q.id, "case": q.case, "workflow": q.family, "type": q.qtype, "raw": p, "calibrated": p}
            for q, p in zip(data["val"], probs)]
    with open(f"runs/baseline-{name}.json", "w") as f:
        json.dump(rows, f)

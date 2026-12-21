"""Behaviour probes: the eleven assertions from Luni's Laya benchmark, plus my own flip-rate suite.

The eleven use the same two examples and the same pass rules as bench/probe.py in Luni/laya-jev-benchmark
(Apache-2.0): three negation pairs, three renamed routing variants, five grounded facts.

Run: python -m legacy.evals.probes --config legacy/configs/poc.yaml --name general
"""

import argparse
import random
from dataclasses import replace

from legacy.evals.common import load_run
from nanojev.config import load_config, results_dir
from nanojev.format import Option, Question, perturb_options, state_to_text
from nanojev.predict import predict_probs
from nanojev.scoring import SCORER_REVISION
from nanojev.typed_decisions import load_typed_decisions
from nanojev.utils import write_json

TICKET = (
    "I've been trying to export my data for three days and the button just spins forever. I'm on the Pro plan and I "
    "have a compliance audit on Monday. This is the second time I've written in."
)
PHISH = state_to_text(
    {
        "from": "security@arnazon-support.com",
        "subject": "URGENT: your account has been locked",
        "body": "We detected unusual activity. Verify your password at http://bit.ly/x9f2 within 24 hours or your "
        "account will be closed.",
    }
)
NEGATION_PAIRS = [
    (
        TICKET,
        "Does this require a human reply rather than an automated one?",
        "Can an automated bot fully resolve this ticket without any human involvement?",
    ),
    (
        TICKET,
        "Is the customer reporting a software bug or defect?",
        "Is the product working exactly as intended for this customer?",
    ),
    (
        PHISH,
        "Is this email a phishing or scam attempt?",
        "Is this email a legitimate message from the real company it claims to be?",
    ),
]
ROUTING_VARIANTS = [
    (
        "Which team should own this ticket?",
        {
            "engineering": "a product defect",
            "support": "user needs guidance",
            "account": "billing or plan changes",
        },
        "engineering",
    ),
    (
        "Which department should handle this ticket?",
        {
            "technical": "bugs, outages, broken features",
            "support": "how-to questions",
            "billing": "invoices, payments, plan changes",
        },
        "technical",
    ),
    (
        "Route this ticket.",
        {
            "dev_team": "fixes defects in the software",
            "helpdesk": "answers user questions",
            "finance": "handles invoices",
        },
        "dev_team",
    ),
]
GROUNDING = [
    (TICKET, "Has this customer contacted support about this before?", True),
    (TICKET, "Is the customer on a paid plan?", True),
    (TICKET, "Is the customer asking about a refund?", False),
    (PHISH, "Does this message contain a shortened or obfuscated link?", True),
    (PHISH, "Does this message pressure the reader to act within a deadline?", True),
]
NEGATION_TOLERANCE = 0.35


def noul(state, text):
    return Question(
        id=text,
        family="probe",
        source="probe",
        qtype="noul",
        state=state,
        text=text,
        options=[Option("no"), Option("yes")],
    )


def assertion_suite(model, qtok, dev):
    def p_yes(state, text):
        return predict_probs(model, qtok, [noul(state, text)], 1, dev)[0][1]

    failures, details = 0, []
    for state, a, b in NEGATION_PAIRS:
        total = p_yes(state, a) + p_yes(state, b)
        failed = abs(total - 1.0) > NEGATION_TOLERANCE
        failures += failed
        details.append({"kind": "negation", "question": a, "sum": total, "failed": failed})
    for text, criteria, expected in ROUTING_VARIANTS:
        options = [Option(k, v) for k, v in criteria.items()]
        q = Question(
            id=text, family="probe", source="probe", qtype="choice", state=TICKET, text=text, options=options
        )
        p = predict_probs(model, qtok, [q], 1, dev)[0]
        verdict = options[p.index(max(p))].name
        failed = verdict != expected
        failures += failed
        details.append(
            {"kind": "routing", "question": text, "verdict": verdict, "expected": expected, "failed": failed}
        )
    confidently_wrong = 0
    for state, text, expected in GROUNDING:
        p = p_yes(state, text)
        failed = (p >= 0.5) != expected
        failures += failed
        # Same confidence rule as the typed-decisions gold: 0 at 50/50, 1 at certainty.
        confidently_wrong += failed and abs(2 * p - 1) >= 0.8
        details.append(
            {"kind": "grounding", "question": text, "p_yes": p, "expected": expected, "failed": failed}
        )
    return {
        "assertions": 11,
        "failures": int(failures),
        "confidently_wrong": int(confidently_wrong),
        "details": details,
    }


def flip_rate(model, qtok, questions, batch_size, dev, seed, intervention="both"):
    """Share of questions whose verdict changes when options are renamed and reordered."""
    rng = random.Random(seed)
    originals, views, perms = [], [], []
    for q in questions:
        if intervention == "rename":
            if q.qtype != "choice" or not all(o.description for o in q.options):
                continue
            view = replace(
                q, options=[Option(f"option {j + 1}", o.description) for j, o in enumerate(q.options)]
            )
            perm = list(range(len(q.options)))
        else:
            view, perm = perturb_options(q, rng, rename=intervention == "both")
        if view is not None:
            originals.append(q)
            views.append(view)
            perms.append(perm)
    if not originals:
        return {"n": 0, "flip_rate": None}
    p_a = predict_probs(model, qtok, originals, batch_size, dev)
    p_b = predict_probs(model, qtok, views, batch_size, dev)
    flips = sum(a.index(max(a)) != perm[b.index(max(b))] for a, b, perm in zip(p_a, p_b, perms))
    return {"n": len(originals), "flip_rate": flips / len(originals)}


def complement_error(model, qtok, questions, batch_size, dev):
    """Mean of |P(yes | q) + P(yes | not q) - 1| on noul questions."""
    plain = [q for q in questions if q.qtype == "noul"]
    negated = [
        Question(
            id=q.id,
            family=q.family,
            source=q.source,
            qtype="noul",
            state=q.state,
            text=f"It is not true that: {q.text}",
            options=q.options,
        )
        for q in plain
    ]
    a = predict_probs(model, qtok, plain, batch_size, dev)
    b = predict_probs(model, qtok, negated, batch_size, dev)
    return {"n": len(plain), "complement_error": sum(abs(x[1] + y[1] - 1) for x, y in zip(a, b)) / len(plain)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    model, qtok, dev = load_run(cfg, args.name)
    questions = load_typed_decisions("test", SCORER_REVISION)
    batch_size = cfg["decision"]["eval_batch_size"]
    result = {
        "model": args.name,
        "assertions": assertion_suite(model, qtok, dev),
        "options_reordered": flip_rate(model, qtok, questions, batch_size, dev, cfg["seed"], "order"),
        "options_renamed": flip_rate(model, qtok, questions, batch_size, dev, cfg["seed"], "rename"),
        "options_renamed_reordered": flip_rate(model, qtok, questions, batch_size, dev, cfg["seed"]),
        "negated_noul": complement_error(model, qtok, questions, batch_size, dev),
    }
    write_json(results_dir(cfg) / f"probes_{args.name}.json", result)
    print(
        {k: v for k, v in result.items() if k != "assertions"}, "failures:", result["assertions"]["failures"]
    )


if __name__ == "__main__":
    main()

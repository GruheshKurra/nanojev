"""Policy pairs for training and for picking the epoch. Same four-cell groups as policytest.py, but no shared
rule wording, direct question, fact field or category. policytest.py stays evaluation only."""

import math
import random
from dataclasses import replace

from nanojev.format import Option, Question, state_to_text
from policytest import DOMAINS as TEST

KINDS = ("limit", "only", "except")
GROUPS = {"train": 50, "dev": 10}  # per domain and rule kind
NOUL = [Option("no"), Option("yes")]

# auto / human: instructions for the two routes. Fields: name in the case, words in the rule, format or values.
DOMAINS = {
    "customer_service": {
        "auto": ["send the money back automatically", "let the bot settle it", "pay the customer without asking anyone"],
        "human": ["pass it to a support colleague", "send it to a team lead", "have a staff member take over"],
        "auto_q": ["Do the written rules let the bot settle this one?", "Can this be paid back with no staff member involved?"],
        "human_q": ["Do the written rules send this one to a staff member?", "Does a support colleague have to take this over?"],
        "number": [("order_value_eur", "the order value", "{} euros", (20, 700)), ("days_since_delivery", "the time since delivery", "{} days", (2, 120)),
                   ("previous_claims", "the number of earlier claims", "{}", (0, 40))],
        "category": [("payment_method", "the payment method", ["card", "voucher", "invoice", "transfer", "cash", "wallet", "cheque"]),
                     ("country", "the country", ["Spain", "Canada", "Kenya", "Norway", "Chile", "India", "Poland"]),
                     ("plan", "the plan", ["basic", "family", "student", "premium", "trial", "annual"])],
    },
    "invoice_processing": {
        "auto": ["pay it straight from the queue", "let the system pay it", "release the payment"],
        "human": ["ask the accounts team to check it", "send it to the controller", "have an accountant look at it"],
        "auto_q": ["Do the written rules let the system pay this one?", "Can this payment be released with nobody checking it?"],
        "human_q": ["Do the written rules send this one to an accountant?", "Does the accounts team have to check this one?"],
        "number": [("amount_gbp", "the amount", "{} pounds", (100, 20000)), ("days_overdue", "the time overdue", "{} days", (1, 90)),
                   ("line_count", "the number of lines", "{}", (1, 60))],
        "category": [("department", "the department", ["marketing", "legal", "research", "facilities", "sales", "training"]),
                     ("currency_code", "the currency", ["CHF", "JPY", "SEK", "AUD", "BRL", "ZAR"]),
                     ("service", "the service", ["cleaning", "printing", "catering", "hosting", "courier", "security"])],
    },
    "security_incidents": {
        "auto": ["dismiss it", "mark it harmless", "file it with no follow-up"],
        "human": ["open an investigation", "give it to the security team", "have a responder look into it"],
        "auto_q": ["Do the written rules let this one be dismissed?", "Can this be marked harmless with no follow-up?"],
        "human_q": ["Do the written rules call for an investigation here?", "Does the security team have to look into this one?"],
        "number": [("megabytes_sent", "the data sent", "{} MB", (5, 4000)), ("devices_affected", "the number of devices", "{}", (1, 80)),
                   ("minutes_active", "the session length", "{} minutes", (2, 600))],
        "category": [("operating_system", "the operating system", ["Windows", "Linux", "macOS", "Android", "iOS", "Solaris"]),
                     ("team", "the team", ["payroll", "design", "logistics", "support", "analytics", "procurement"]),
                     ("network", "the network", ["guest", "warehouse", "laboratory", "branch", "partner", "campus"])],
    },
    "agent_trace_observability": {
        "auto": ["let the run carry on", "leave the agent alone", "allow it to finish"],
        "human": ["ask a person to check the run", "send it to an operator", "have an engineer look at it"],
        "auto_q": ["Do the written rules let this run carry on?", "Can the agent finish with nobody checking it?"],
        "human_q": ["Do the written rules send this run to an operator?", "Does a person have to check this run?"],
        "number": [("cost_cents", "the cost", "{} cents", (5, 900)), ("files_changed", "the number of files changed", "{}", (1, 150)),
                   ("runtime_seconds", "the run time", "{} seconds", (10, 3000))],
        "category": [("environment", "the environment", ["staging", "sandbox", "demo", "nightly", "preview", "backup"]),
                     ("language", "the language", ["Python", "Rust", "Go", "Kotlin", "Ruby", "Swift"]),
                     ("requested_by", "the requester", ["finance", "operations", "editorial", "archive", "outreach", "planning"])],
    },
}
LIMITS = [("at most", "more than"), ("no more than", "over"), ("not greater than", "greater than"), ("no higher than", "higher than")]


def cap(s):
    return s[0].upper() + s[1:]


def rule_text(rng, kind, words, value, auto, human):
    """Returns a template that takes the rule's value, so one group keeps one wording."""
    if kind == "limit":
        low, high = rng.choice(LIMITS)
        first, second = ((low, auto), (high, human)) if rng.random() < 0.5 else ((high, human), (low, auto))
        form = rng.choice(["If {w} is {a} {v}, {x}. If it is {b} {v}, {y}.", "{X} when {w} is {a} {v}. {Y} when it is {b} {v}.",
                           "Check {w}. When it is {a} {v}, {x}; when it is {b} {v}, {y}."])
        return lambda v: form.format(w=words, a=first[0], b=second[0], v=value(v), x=first[1], y=second[1], X=cap(first[1]), Y=cap(second[1]))
    named, rest = (auto, human) if kind == "only" else (human, auto)
    form = rng.choice(["If {w} is {v}, {n}. Otherwise, {r}.", "{R} unless {w} is {v}. In that case, {n}.",
                       "{N} when {w} is {v}. In every remaining case, {r}.", "Normally, {r}. The exception is when {w} is {v}: then {n}."])
    return lambda v: form.format(w=words, v=value(v), n=named, r=rest, N=cap(named), R=cap(rest))


def build(trained, split, groups=None):
    """One entry per question: the question with a one-hot target, plus group, cell and the correct route."""
    rng = random.Random({"train": 1, "dev": 2}[split])
    items = []
    for domain, spec in DOMAINS.items():
        old = trained[(domain, TEST[domain]["trained"])]
        for kind in KINDS:
            for g in range(groups or GROUPS[split]):
                fields = {f[0]: rng.randint(*f[3]) for f in spec["number"]} | {f[0]: rng.choice(f[2]) for f in spec["category"]}
                if kind == "limit":
                    field, words, fmt, (low, high) = rng.choice(spec["number"])
                    small, rule_lo, middle, rule_hi, large = sorted(rng.sample(range(low, high + 1), 5))
                    cells = [(middle, rule_hi, True), (middle, rule_lo, False), (small, rule_lo, True), (large, rule_hi, False)]
                    value = fmt.format
                else:
                    field, words, values = rng.choice(spec["category"])
                    a, b = rng.sample(values, 2)
                    same = kind == "only"
                    cells, value = [(a, a, same), (a, b, not same), (b, b, same), (b, a, not same)], str
                others = rng.sample([f for f in fields if f != field], rng.randint(0, 3))
                text = rule_text(rng, kind, words, value, rng.choice(spec["auto"]), rng.choice(spec["human"]))
                asks_auto = rng.random() < 0.5
                ask = rng.choice(spec["auto_q" if asks_auto else "human_q"])
                for cell, (fact, rule, auto) in enumerate(cells):
                    case = {k: fields[k] for k in others} | {field: fact}
                    state = state_to_text({"case": case, "policy": text(rule)})
                    group = f"policy-{split}/{domain}/{kind}/{g:02d}"
                    route = TEST[domain]["auto" if auto else "human"]
                    base = {"group": group, "cell": cell, "kind": kind, "field": field, "fact": fact, "rule": rule, "auto": auto}
                    items.append({**base, "ask": "trained", "q": replace(
                        old, id=f"{group}/{cell}/trained", state=state, case=group, gold=None, reference_gold=None, gold_order=None,
                        target=[float(o.name == route) for o in old.options])})
                    yes = float(asks_auto == auto)
                    items.append({**base, "ask": "direct", "q": Question(
                        f"{group}/{cell}/direct", domain, "policytrain", "noul", state, ask, list(NOUL), target=[1 - yes, yes], case=group)})
    return items


def policy_scores(probs, items):
    """Cross-entropy, accuracy over all options, and policy pairs (same case, only the rule changes) both right."""
    right = {(i["group"], i["ask"], i["cell"]): max(range(len(p)), key=p.__getitem__) == i["q"].target.index(1.0) for i, p in zip(items, probs, strict=True)}
    pairs = [right[g, a, c] and right[g, a, c + 1] for g, a, c in right if c in (0, 2) and not (c == 2 and "/limit/" in g)]
    ce = -sum(math.log(max(p[i["q"].target.index(1.0)], 1e-12)) for i, p in zip(items, probs)) / len(items)
    return {"ce": ce, "accuracy": sum(right.values()) / len(right), "pair": sum(pairs) / len(pairs)}


if __name__ == "__main__":
    import json

    from policytest import trained_questions
    trained = trained_questions()
    for split in GROUPS:
        items = build(trained, split)
        print(split, len(items), "questions,", len({i["group"] for i in items}), "groups")
        for i in items:
            if i["group"].endswith("/04") and i["ask"] == "direct" and i["cell"] < 2:
                print(i["q"].state, "|", i["q"].text, "|", "yes" if i["q"].target[1] else "no")

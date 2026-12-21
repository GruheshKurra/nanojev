import json
import re
from collections import defaultdict

import pytest

import policytest
import policytrain
from policytest import trained_questions

HUMAN = re.compile(r"colleague|team lead|staff member|accounts team|controller|accountant|investigation|security team|responder|person|operator|engineer", re.I)


@pytest.fixture(scope="module")
def sets():
    trained = trained_questions()
    return {s: policytrain.build(trained, s) for s in ("train", "dev")} | {"test": policytest.build(trained)}


def solve(policy, fact):
    """Reads the visible rule only: true when the case takes the automatic route."""
    policy = re.sub(r"without asking anyone|nobody", "", policy)
    limits = list(re.finditer(r"(at most|no more than|not greater than|no higher than|more than|over|greater than|higher than) (\d+)", policy))
    if limits:
        clauses = re.split(r"(?<=\.) (?=[A-Z])|; ", policy)
        for clause in clauses:
            m = re.search(r"(at most|no more than|not greater than|no higher than|more than|over|greater than|higher than) (\d+)", clause)
            if m:
                low = m[1] in ("at most", "no more than", "not greater than", "no higher than")
                if (fact <= int(m[2])) == low:
                    return not HUMAN.search(clause)
        raise AssertionError(policy)
    named = re.search(r" is (?!when\b)(\w+)", policy)[1] == fact
    parts = re.split(r"(?<=\.) ", policy)
    if " unless " in policy:
        chosen = parts[1] if named else parts[0]
    elif policy.startswith("Normally"):
        chosen = parts[1] if named else parts[0]
    else:
        chosen = parts[0] if named else parts[1]
    return not HUMAN.search(chosen)


def test_labels_match_an_independent_reading(sets):
    for split in ("train", "dev"):
        for i in sets[split]:
            state = json.loads(i["q"].state)
            auto = solve(state["policy"], state["case"][i["field"]])
            assert auto == i["auto"], i["q"].state
            if i["ask"] == "direct":
                asks_human = bool(HUMAN.search(re.sub(r"with (no staff member|nobody)", "", i["q"].text)))
                assert i["q"].target == ([0, 1] if auto != asks_human else [1, 0]), i["q"].text
            else:
                spec = policytest.DOMAINS[i["q"].family]
                assert i["q"].options[i["q"].target.index(1)].name == spec["auto" if auto else "human"]


def test_groups_are_balanced_and_only_the_rule_changes(sets):
    for split in ("train", "dev"):
        groups = defaultdict(dict)
        for i in sets[split]:
            if i["ask"] == "direct":
                groups[i["group"]][i["cell"]] = i
        for g in groups.values():
            assert sum(i["auto"] for i in g.values()) == 2 and g[0]["auto"] != g[1]["auto"]
            a, b = json.loads(g[0]["q"].state), json.loads(g[1]["q"].state)
            assert a.pop("policy") != b.pop("policy") and a == b


def test_nothing_is_shared_with_the_test(sets):
    def words(items):
        return {w for i in items for w in re.findall(r"[a-z_]+", json.dumps(json.loads(i["q"].state)["policy"]).lower())}

    def values(module):
        return {v for d in module.DOMAINS.values() for c in (d["category"] if isinstance(d["category"], list) else [d["category"]]) for v in c[2]}

    def fields(module):
        return {c[0] if isinstance(d[k], list) else c[1] for d in module.DOMAINS.values() for k in ("number", "category")
                for c in (d[k] if isinstance(d[k], list) else [d[k]])}

    train, test = sets["train"] + sets["dev"], sets["test"]
    assert not {v.lower() for v in values(policytrain)} & {v.lower() for v in values(policytest)}
    assert not fields(policytrain) & fields(policytest)
    assert not {i["q"].text for i in train if i["ask"] == "direct"} & {i["q"].text for i in test if i["ask"] == "direct"}
    train_text = " ".join(json.loads(i["q"].state)["policy"].lower() for i in train)
    for phrase in ("up to", "above", "all other", *(d[k] for d in policytest.DOMAINS.values() for k in ("auto_text", "human_text"))):
        assert phrase not in train_text, phrase
    assert not {i["q"].state for i in sets["train"]} & {i["q"].state for i in sets["dev"]}


def test_scores_reward_only_following_the_rule(sets):
    items = sets["dev"]
    perfect = [[0.9 if t else 0.1 / (len(i["q"].target) - 1) for t in i["q"].target] for i in items]
    assert policytrain.policy_scores(perfect, items)["pair"] == 1
    constant = [[1.0] + [0.0] * (len(i["q"].target) - 1) for i in items]
    assert policytrain.policy_scores(constant, items)["pair"] == 0

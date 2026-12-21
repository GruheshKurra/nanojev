import json
import re
from collections import defaultdict

import pytest

from policytest import DOMAINS, build, trained_questions


@pytest.fixture(scope="module")
def items():
    return build(trained_questions())


def solve(state):
    """Reads only the visible text, so it does not share logic with the generator."""
    policy = state["policy"]
    human = re.compile(r"human|analyst")
    fact = next(v for part in state.values() if isinstance(part, dict) for k, v in part.items()
                if k in {f for d in DOMAINS.values() for f in (d["number"][1], d["category"][1])})
    sentences = [s for s in policy.split(".") if s.strip()]
    if len(sentences) == 1:
        return not human.search(policy)
    for s in sentences:
        limit = re.search(r"(up to|above) \$?(\d+)", s)
        if limit:
            applies = fact <= int(limit[2]) if limit[1] == "up to" else fact > int(limit[2])
        elif "other" in s:
            applies = all(str(fact) not in t for t in sentences)
        else:
            applies = str(fact) in s
        if applies:
            return not human.search(s)
    raise AssertionError(policy)


def test_labels_match_an_independent_reading(items):
    for i in items:
        assert solve(json.loads(i["q"].state)) == i["auto"], i["q"].id


def test_direct_question_polarity(items):
    for i in items:
        if i["ask"] == "direct":
            asks_human = bool(re.search(r"must", i["q"].text))
            assert (i["human_name"] == "yes") == asks_human


def test_neither_rule_nor_fact_alone_predicts_the_answer(items):
    groups = defaultdict(list)
    for i in items:
        if i["ask"] == "direct" and i["control"] == "rule":
            groups[i["group"]].append(i)
    by = {key: defaultdict(list) for key in ("fact", "rule")}
    for g in groups.values():
        assert sum(i["auto"] for i in g) == 2
        a, b = json.loads(g[0]["q"].state), json.loads(g[1]["q"].state)
        assert g[0]["auto"] != g[1]["auto"] and a.pop("policy") != b.pop("policy") and a == b
        if g[0]["kind"] != "limit":
            for key in by:
                for i in g:
                    by[key][(i["group"], i[key])].append(i["auto"])
    for table in by.values():
        assert all(sum(v) * 2 == len(v) for v in table.values())


def test_ids_unique_and_trained_text_verbatim(items):
    assert len({i["q"].id for i in items}) == len(items)
    trained = trained_questions()
    for i in items:
        if i["ask"] == "trained":
            old = trained[(i["domain"], DOMAINS[i["domain"]]["trained"])]
            assert i["q"].text == old.text and i["q"].options == old.options
            assert {i["auto_name"], i["human_name"]} <= {o.name for o in old.options}


def test_policy_reads_as_english(items):
    for i in items:
        policy = json.loads(i["q"].state)["policy"]
        assert not re.search(r"from (are|continue)|for (are|continue)", policy), policy

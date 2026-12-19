"""Policy design invariants and rendered-text oracle fixtures. Run on the approved pod only."""

import random
from collections import Counter

import pytest

from mini import benchmark as bench
from nanojev.format import Option, Question


@pytest.mark.parametrize(
    ("state", "policy", "eligible"),
    [
        ("Amount = 55.", "the amount is below 55", False),
        ("Amount = 55.", "the amount is at most 55", True),
        ("Time = 09:45.", "the recorded time is at or after 10:00 and before 12:00 on the same day", False),
        ("Time = 10:00.", "the recorded time is at or after 10:00 and before 12:00 on the same day", True),
        ("Time = 12:00.", "the recorded time is at or after 10:00 and before 12:00 on the same day", False),
        (
            "Time = 12:00.",
            "the recorded time is at or after 10:00 and no later than 12:00 on the same day",
            True,
        ),
        ("Units = 90. Reserved units = 30.", "stock on hand minus reserved units is below 60", False),
        ("Units = 90. Reserved units = 31.", "stock on hand minus reserved units is below 60", True),
        ("Units = 90. Reserved units = 30.", "stock on hand minus reserved units is at most 60", True),
        ("Codes = C, F, J.", "the record contains both documents F and C", True),
        ("Codes = C, F, J.", "the record contains both documents F and X", False),
        ("Codes = C, F, J.", "the record contains both documents X and C", False),
    ],
)
def test_rendered_decisions_ignore_stale_gold_and_names(state, policy, eligible):
    options = [Option("approve", "Ineligible."), Option("reject", "Eligible.")]
    q = Question(
        "id",
        "fixture",
        "fixture",
        "choice",
        state,
        f"The request qualifies if {policy}.",
        options,
        gold=int(not eligible),
    )
    assert bench.oracle(q) == int(eligible)
    q.options.reverse()
    assert bench.oracle(q) == int(not eligible)


def test_domain_holdout_and_template_balance():
    domains = set()
    operators = set()
    for partition, kinds in [
        ("dev", {"flag"}),
        ("cal", {"match"}),
        ("final", {"refund", "clock", "inventory", "documents"}),
    ]:
        suite = bench.generate(partition)
        assert len(suite) == bench.SIZES[partition] * 12
        families = {r["question"]["family"] for r in suite}
        assert len(families) == 4 and not families & domains
        assert {r["operator"] for r in suite} == kinds and not operators & kinds
        domains.update(families)
        operators.update(kinds)
        if partition == "final":
            counts = Counter(
                (r["operator"], r["template"], r["correct"], r["question"]["gold"])
                for r in suite
                if r["view"] == "original"
            )
            assert len(counts) == 4 * 5 * 2 * 2 and set(counts.values()) == {5}


@pytest.mark.parametrize("family", range(4))
def test_crossed_views_and_missing_evidence(family):
    for i in range(16):
        rows = bench.group("final", family, i, random.Random(170 + i))
        views = {r["view"]: r for r in rows}
        q = {r["view"]: Question.from_json(r["question"]) for r in rows}
        assert set(views) == set(bench.VIEWS)
        assert views["original"]["correct"] != views["reverse"]["correct"]
        assert views["original"]["correct"] == views["same"]["correct"]
        assert len({q[v].state for v in ("original", "pass0", "fail0")}) == 3
        for suffix, policy in [("0", "original"), ("1", "reverse")]:
            for name, action in [("pass", 0), ("fail", 1)]:
                view = name + suffix
                assert q[view].text == q[policy].text
                assert q[view].options == q[policy].options
                assert views[view]["correct"] == action
                assert q[view].state == q[name + "0"].state
        # Filling in the missing evidence with either control gives opposite actions.
        hidden = q["hidden"]
        assert hidden.gold is None and bench.oracle(hidden) is None
        assert hidden.text == q["original"].text
        for view in ["pass0", "fail0"]:
            hidden.state = q[view].state
            assert bench.oracle(hidden) == q[view].gold
        assert all(q[v].state == q["original"].state for v in ("same", "reverse"))
        assert len({len(q[v].text) for v in ("original", "reverse", "same")}) == 1
        changes = [
            {j for j, letter in enumerate(q[v].text) if letter != q["original"].text[j]}
            for v in ("reverse", "same")
        ]
        assert changes[0] and changes[0] == changes[1]
        if family == 3:
            assert len({len(r["fact"]) for r in rows[:6]}) == 1
            assert all(len(r["threshold"]) == 2 for r in rows)


def test_length_mismatch_fails_closed():
    class Unequal:
        @staticmethod
        def encode(q):
            return {"opt_pos": [1 if q.id.endswith("/reverse") else 2, 4]}

    with pytest.raises(ValueError, match="token-matched"):
        bench.generate("dev", qtok=Unequal())


def test_compound_oracle_checks_rendering():
    suite = bench.compound()
    assert len(suite) == 7 * 24 * 2
    for q in bench.questions(suite):
        assert bench.compound_oracle(q) == q.gold
        q.options.reverse()
        assert bench.compound_oracle(q) == 1 - q.gold
        q.state = "Application 99. Age 21. Membership inactive. Remaining seats 19."
        q.text = "An applicant qualifies if the age is below 21."
        assert q.options[bench.compound_oracle(q)].name == "refer"
        q.text = "An applicant qualifies if the age is at most 21."
        assert q.options[bench.compound_oracle(q)].name == "accept"

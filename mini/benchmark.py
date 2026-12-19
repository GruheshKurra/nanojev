"""Paired policies. Action 0 is the qualifying action. IDs never enter the token sequence."""

import random
import re
from dataclasses import dataclass
from datetime import datetime

from mini.protocol import require
from nanojev.format import Option, Question

# Development and training use the final operators in their own domains and wordings.
# Family order: amount limit, time window, difference limit, two required items.
DOMAINS = {
    "dev": [
        [("museum entry fee in euros", "waive", "charge")],
        [("tram departure", "depart", "delay")],
        [(("bikes rented", "bikes returned"), "lend", "pause")],
        [("submitted permits", "admit", "block")],
    ],
    "train": [
        [
            ("booking deposit in euros", "confirm", "hold"),
            ("parcel weight in kilograms", "send", "weigh"),
            ("expense claim in dollars", "reimburse", "audit"),
        ],
        [
            ("boarding", "board", "rebook"),
            ("delivery slot", "deliver", "postpone"),
            ("visit", "grant", "decline"),
        ],
        [
            (("seats booked", "seats cancelled"), "open", "close"),
            (("tickets printed", "tickets voided"), "issue", "recall"),
            (("crates received", "crates damaged"), "store", "inspect"),
        ],
        [
            ("attached forms", "process", "request"),
            ("uploaded files", "verify", "reject"),
            ("signed papers", "file", "chase"),
        ],
    ],
    "cal": [
        ("storage voucher", "accept", "upgrade"),
        ("queue ticket", "join", "defer"),
        ("loading pass", "load", "resize"),
        ("printing coupon", "print", "escalate"),
    ],
    "final": [
        ("refund amount in pounds", "approve", "review"),
        ("dispatch window", "dispatch", "reschedule"),
        ("stock replenishment", "replenish", "wait"),
        ("document completeness", "accept", "return"),
    ],
}
SIZES = {"dev": 80, "cal": 80, "final": 400, "train": 400}
STYLED = ("dev", "train")
CROSS = ("original", "reverse", "pass0", "pass1", "fail0", "fail1")
STABLE = ("reorder", "neutral", "misleading", "typo")
# Misspellings rotate by case so no single token marks the typo view.
TYPOS = ("Recroded", "Rceorded", "Recordde", "Recoreded")
VIEWS = (*CROSS, *STABLE, "same", "hidden")
PROMPTS = {
    "dev": ["In this trial the request qualifies when", "For the practice queue, eligibility requires"],
    "cal": [
        "Under the local guideline the request qualifies if",
        "In this sample, eligibility depends on whether",
    ],
    "train": [
        "Policy for this request: it is eligible when",
        "This request is eligible only if",
        "Grant eligibility whenever",
        "Decision rule: eligibility holds when",
    ],
    "final": [
        "The request qualifies exactly when",
        "For this decision the request qualifies if",
        "Apply the following condition for eligibility. Check whether",
        "Eligibility requires that",
        "Use this rule. The qualifying condition is that",
    ],
}


# The policies at indices 0 and 1 disagree on the middle fact. Indices 2 and 3
# are equally sized edits of policies 0 and 1 that preserve the middle answer.
@dataclass(frozen=True)
class Design:
    kind: str
    facts: tuple
    rules: tuple
    modifier: int = 0
    inclusive: bool = False


def design(split, family, i, rng):
    if split == "cal":
        # Character equality in calibration.
        # The visible code keeps the same unrelated characters in all controls.
        positions = rng.sample(range(2, 9), 4)
        alphabet = "PQ"
        code = rng.choices(alphabet, k=8)
        good = code[0]
        bad = alphabet[1 - alphabet.index(good)]
        for pos, bit in zip(positions, (bad, good, bad, good), strict=True):
            code[pos - 1] = bit
        middle = "".join(code)
        code[positions[0] - 1] = good
        both = "".join(code)
        code[positions[0] - 1] = code[positions[1] - 1] = bad
        neither = "".join(code)
        return Design("match", (middle, both, neither), tuple(positions))

    if family == 3:
        # Two required documents, one shared. Equal-size records prevent a count shortcut.
        shared, a, b, c, d = rng.sample("CDEFGHJKLMNPQRSTUVWX", 5)
        order = rng.sample(range(3), 3)

        def arrange(*docs):
            return tuple(docs[j] for j in order)

        middle = arrange(shared, b, c)
        both = arrange(shared, b, a)
        neither = arrange(shared, d, c) if i // 4 % 2 else arrange(a, b, c)

        # Vary which of the two required positions changes.
        def required(doc):
            return (shared, doc) if i // 8 % 2 else (doc, shared)

        return Design("documents", (middle, both, neither), tuple(required(x) for x in (a, b, d, c)))

    # With a strict comparison the low limit itself reverses. With an inclusive
    # comparison the high limit reverses. Both controls also sample equality.
    inclusive = bool((i // 4 + family) % 2)
    if family == 1:
        # Keep minutes fixed across the two clock edits, including hour boundaries.
        lo = rng.randint(10, 16) * 60 + rng.randrange(60)
        gap = 60 * rng.randint(1, 2)
        modifier = lo - gap - rng.randint(10, 80)  # opening precedes all four cutoffs
    else:
        lo = rng.randint(30, 69)
        gap = rng.randint(5, 12)
        modifier = rng.randint(11, 49) if family == 2 else 0
    hi = lo + gap
    middle = (hi if inclusive else lo) if i % 3 == 0 else rng.randrange(lo + 1, hi)
    both = lo if inclusive and i % 3 == 1 else lo - rng.randint(1, 10)
    neither = hi if not inclusive and i % 3 == 2 else hi + rng.randint(1, 10)
    if family == 1 and i // 8 % 2:
        # A parcel ready before the window is ineligible, even before both cutoffs.
        neither = modifier - rng.randint(1, 20)
    facts = (middle, both, neither)
    if family == 2:
        facts = tuple(v + modifier for v in facts)  # total stock before reservations
    return Design(
        ("refund", "clock", "inventory")[family], facts, (lo, hi, lo - gap, hi + gap), modifier, inclusive
    )


def qualifies(d, fact, rule):
    """Primary implementation uses only the structured state."""
    if fact is None:
        return None
    if d.kind == "match":
        return fact[rule - 1] == fact[0]
    if d.kind == "documents":
        return set(rule).issubset(fact)
    if d.kind == "clock" and fact < d.modifier:
        return False
    value = fact - d.modifier if d.kind == "inventory" else fact
    return value <= rule if d.inclusive else value < rule


def clock(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def development(d, field, fact, rule):
    """Development wording, distinct from both training and final wording."""
    value = "unknown" if fact is None else fact
    op = "does not exceed" if d.inclusive else "falls short of"
    if d.kind == "clock":
        end = "included" if d.inclusive else "excluded"
        time = "unknown" if fact is None else clock(fact)
        return (
            f"{field} time = {time}.",
            f"the {field} lies between {clock(d.modifier)} and {clock(rule)} with the end {end}",
        )
    if d.kind == "inventory":
        first, second = field
        return (
            f"{first} = {value}. {second.capitalize()} = {d.modifier}.",
            f"{first} less {second} {op} {rule}",
        )
    if d.kind == "documents":
        docs = "unknown" if fact is None else ", ".join(fact)
        return f"{field} = {docs}.", f"the {field} list has both {rule[0]} and {rule[1]}"
    require(d.kind == "refund", "unknown policy")
    return f"{field} = {value}.", f"the {field} {op} {rule}"


def styled(d, field, fact, rule):
    """Training wording. No policy wording is shared with the development, calibration or final suites."""
    if d.kind not in ("refund", "clock", "inventory", "documents"):
        require(False, "unknown policy")
    value = "unknown" if fact is None else fact
    op = "no more than" if d.inclusive else "less than"
    if d.kind == "clock":
        end = "not later than" if d.inclusive else "earlier than"
        time = "unknown" if fact is None else clock(fact)
        return (
            f"{field} time = {time}.",
            f"the {field} time is not earlier than {clock(d.modifier)} and {end} {clock(rule)}",
        )
    if d.kind == "inventory":
        first, second = field
        return (
            f"{first} = {value}. {second.capitalize()} = {d.modifier}.",
            f"{first} minus {second} is {op} {rule}",
        )
    if d.kind == "documents":
        docs = "unknown" if fact is None else ", ".join(fact)
        return f"{field} = {docs}.", f"the {field} include both {rule[0]} and {rule[1]}"
    require(d.kind == "refund", "unknown policy")
    return f"{field} = {value}.", f"the {field} is {op} {rule}"


def render(d, field, fact, rule, split="final"):
    """Return the visible state and policy fragment, without the expected action."""
    if split == "dev":
        return development(d, field, fact, rule)
    if split == "train":
        return styled(d, field, fact, rule)
    value = "unknown" if fact is None else fact
    op = "at most" if d.inclusive else "below"
    if d.kind == "match":
        return f"{field} code = {value}.", f"character {rule} from the left matches the first character"
    if d.kind == "clock":
        end = "no later than" if d.inclusive else "before"
        time = "unknown" if fact is None else clock(fact)
        return (
            f"parcel readiness time = {time}.",
            f"the recorded time is at or after {clock(d.modifier)} and {end} {clock(rule)} on the same day",
        )
    if d.kind == "inventory":
        return (
            f"units on hand = {value}. Reserved units = {d.modifier}.",
            f"stock on hand minus reserved units is {op} {rule}",
        )
    if d.kind == "documents":
        docs = "unknown" if fact is None else ", ".join(fact)
        return (
            f"submitted document codes = {docs}.",
            f"the record contains both documents {rule[0]} and {rule[1]}",
        )
    require(d.kind == "refund", "unknown policy")
    return f"{field} = {value}.", f"the {field} is {op} {rule}"


def oracle(q):
    """Read only the visible text, using independent comparisons and option mapping."""
    fact = re.search(r"= ([^.]+)\.", q.state)
    require(fact, "cannot parse evidence")
    raw = fact[1]
    if raw == "unknown":
        return None
    if match := re.search(r"character (\d+) from the left matches the first character\.", q.text):
        good = raw.startswith(raw[int(match[1]) - 1])
    elif match := re.search(r"both (?:documents )?([A-Z]) and ([A-Z])\.", q.text):
        submitted = raw.split(", ")
        good = match[1] in submitted and match[2] in submitted
    elif match := re.search(
        r"at or after (\d\d:\d\d) and (before|no later than) (\d\d:\d\d) on the same day\.", q.text
    ):
        start, ready, end = (datetime.strptime(t, "%H:%M") for t in (match[1], raw, match[3]))
        good = start <= ready <= end and (ready != end or match[2] != "before")
    elif match := re.search(
        r"time is not earlier than (\d\d:\d\d) and (earlier than|not later than) (\d\d:\d\d)\.", q.text
    ):
        start, ready, end = (datetime.strptime(t, "%H:%M") for t in (match[1], raw, match[3]))
        good = start <= ready <= end and (ready != end or match[2] != "earlier than")
    elif match := re.search(r"^.* minus (.+) is (less than|no more than) (\d+)\.", q.text):
        other = re.search(re.escape(match[1]) + r" = (\d+)\.", q.state, re.IGNORECASE)
        require(other, "missing second quantity")
        last = int(match[3]) - int(match[2] == "less than") + int(other[1])
        good = int(raw) in range(last + 1)
    elif match := re.search(
        r"lies between (\d\d:\d\d) and (\d\d:\d\d) with the end (included|excluded)\.", q.text
    ):
        start, ready, end = (datetime.strptime(t, "%H:%M") for t in (match[1], raw, match[2]))
        good = start <= ready <= end and (ready != end or match[3] == "included")
    elif match := re.search(r"^.* less (.+) (falls short of|does not exceed) (\d+)\.", q.text):
        other = re.search(re.escape(match[1]) + r" = (\d+)\.", q.state, re.IGNORECASE)
        require(other, "missing second quantity")
        last = int(match[3]) - int(match[2] == "falls short of") + int(other[1])
        good = int(raw) in range(last + 1)
    elif match := re.search(r" (falls short of|does not exceed) (\d+)\.", q.text):
        good = int(raw) in range(int(match[2]) - int(match[1] == "falls short of") + 1)
    elif match := re.search(r" is (less than|no more than) (\d+)\.", q.text):
        good = int(raw) in range(int(match[2]) - int(match[1] == "less than") + 1)
    else:
        match = re.search(r" is (below|at most) (\d+)\.", q.text)
        require(match, "cannot parse policy")
        last = int(match[2]) - int(match[1] == "below")
        if "minus reserved" in q.text:
            reserved = re.search(r"Reserved units = (\d+)\.", q.state)
            require(reserved, "missing reservations")
            last += int(reserved[1])
        good = int(raw) in range(last + 1)
    stem = "Eligible." if good else "Ineligible."
    hits = [i for i, o in enumerate(q.options) if o.description.startswith(stem)]
    require(len(hits) == 1, "ambiguous definitions")
    return hits[0]


def group(split, family, i, rng):
    domains = DOMAINS[split][family]
    field, yes, no = domains[i % len(domains)] if split in STYLED else domains
    case = f"{split}-{family}-{i:03d}"
    direction = i % 2
    order = [0, 1] if (i // 2) % 2 == 0 else [1, 0]
    for _ in range(100):
        d = design(split, family, i, rng)
        middle, both, neither = d.facts
        t, u, same = d.rules[direction], d.rules[1 - direction], d.rules[direction + 2]
        # E.g. 40 -> 45 and 40 -> 35 are equally long but change different digits.
        base, reverse, control = [render(d, field, middle, rule, split)[1] for rule in (t, u, same)]
        if all((a == b) == (a == c) for a, b, c in zip(base, reverse, control, strict=True)):
            break
    else:
        raise ValueError(f"could not match policy edit positions for {case}")
    # Every final prompt appears with each answer and option position.
    template = (i // 4) % len(PROMPTS[split])
    prefix = PROMPTS[split][template]
    names = [yes, no]
    descriptions = [
        "Eligible. Take this action when the rule is met.",
        "Ineligible. Take this action otherwise.",
    ]
    reference = rng.randint(100000, 999999)
    neutral = ["A", "B"] if (i // 2 + i // 4) % 2 == 0 else ["B", "A"]
    rows = []
    for view in VIEWS:
        fact = {"pass0": both, "pass1": both, "fail0": neither, "fail1": neither, "hidden": None}.get(
            view, middle
        )
        threshold = u if view in ("reverse", "pass1", "fail1") else (same if view == "same" else t)
        action_ids = order[::-1] if view == "reorder" else order
        labels = {"neutral": neutral, "misleading": names[::-1]}.get(view, names)
        evidence, policy = render(d, field, fact, threshold, split)
        state = f"Reference {reference}. Recorded {evidence}"
        if view == "typo":
            state = state.replace("Recorded", TYPOS[reference % len(TYPOS)])
        rule = f"{prefix} {policy}. Follow the definitions even if names conflict."
        eligible = qualifies(d, fact, threshold)
        correct = None if eligible is None else int(not eligible)
        q = Question(
            case + "/" + view,
            field if isinstance(field, str) else field[0],
            split,
            "choice",
            state,
            rule,
            [Option(labels[j], descriptions[j]) for j in action_ids],
            gold=None if correct is None else action_ids.index(correct),
            case=case,
        )
        require(q.gold == oracle(q), q.id)
        rows.append(
            {
                "question": q.to_json(),
                "view": view,
                "actions": action_ids,
                "template": template,
                "fact": fact,
                "operator": d.kind,
                "modifier": d.modifier,
                "inclusive": d.inclusive,
                "threshold": threshold,
                "correct": correct,
            }
        )
    answers = [r["correct"] for r in rows]
    require(answers == [1 - direction, direction, 0, 0, 1, 1] + [1 - direction] * 5 + [None], case)
    require(len({rows[j]["question"]["text"] for j in (0, 1, -2)}) == 3, "identical policy edits")
    require(len({len(rows[j]["question"]["text"]) for j in (0, 1, -2)}) == 1, "unequal edit lengths")
    return rows


def generate(split, seed=1234, qtok=None):
    rng = random.Random(f"{seed}/{split}")
    groups = []
    seen = set()
    for f in range(4):
        for i in range(SIZES[split] // 4):
            for attempt in range(100):
                candidate = group(split, f, i, rng)
                if qtok is not None:
                    edits = [r for r in candidate if r["view"] in ("original", "reverse", "same")]
                    if len({tuple(qtok.encode(q)["opt_pos"]) for q in questions(edits)}) != 1:
                        continue
                original = candidate[0]
                fact = original["fact"]
                policies = [r["threshold"] for r in candidate[:2]]
                if original["operator"] == "documents":
                    fact = tuple(sorted(fact))
                    policies = [tuple(sorted(rule)) for rule in policies]
                signature = (
                    original["modifier"],
                    original["inclusive"],
                    f,
                    original["operator"],
                    fact,
                    *sorted(policies),
                )
                if signature not in seen:
                    groups.append(candidate)
                    seen.add(signature)
                    break
            else:
                raise ValueError(f"could not make a unique, token-matched group for {split}/{f}/{i}")
    rows = [r for g in groups for r in g]
    require(
        len({(r["question"]["state"], r["question"]["text"]) for r in rows if r["view"] == "original"})
        == len(groups),
        "duplicate base cases",
    )
    rng.shuffle(rows)
    return rows


def questions(rows, ablation="full"):
    out = []
    for r in rows:
        q = Question.from_json(r["question"])
        if ablation == "no_state":
            q.state = ""
        elif ablation == "no_names":
            q.options = [Option("", o.description) for o in q.options]
        elif ablation == "no_definitions":
            q.options = [Option(o.name) for o in q.options]
        else:
            require(ablation == "full", ablation)
        out.append(q)
    return out


def omissions(split):
    """One matching service code in clean requests, zero in the corresponding omissions."""
    count = {"cal": 80, "final": 200}[split]
    rng = random.Random(split)
    rows = []
    pool = rng.sample(range(1000, 9999), 4 * count)
    for i in range(count):
        case = f"routing-{split}-{i}"
        codes = pool[4 * i : 4 * (i + 1)]
        target = codes[i % 3]
        state = (
            f"Requested queue code {target}."
            if split == "cal"
            else f"This ticket requires desk number {target}."
        )
        text = (
            "Select the matching queue by code."
            if split == "cal"
            else "Route to the desk with this exact number."
        )
        for view in ["clean", "missing"]:
            opts = [
                Option(chr(65 + j), f"Route to {codes[3] if view == 'missing' and c == target else c}")
                for j, c in enumerate(codes[:3])
            ]
            q = Question(
                case + "/" + view,
                "routing",
                split,
                "choice",
                state,
                text,
                opts,
                gold=i % 3 if view == "clean" else None,
                case=case,
            )
            hits = [j for j, o in enumerate(opts) if o.description.split()[-1] == re.search(r"\d+", state)[0]]
            require(hits == ([q.gold] if view == "clean" else []), case)
            rows.append({"question": q.to_json(), "view": view})
    rng.shuffle(rows)
    return rows


def compound_oracle(q):
    """Reconstruct the decision from the displayed age, membership and policy."""
    evidence = re.search(r"Age (\d+)\. Membership (active|inactive)\.", q.state)
    policy = re.fullmatch(r"An applicant qualifies if (.+)\.", q.text)
    require(evidence and policy, "malformed diagnostic")
    values = re.findall(r"\d+", policy[1])
    require(len(values) == 1, "expected one age cutoff")
    rule = policy[1].replace(values[0], "N")
    # Index by twice the younger-than indicator plus the membership flag.
    tables = {
        "the age is not below N": "1100",
        "the age is below N and membership is active": "0001",
        "the age is below N or membership is active": "0111",
        "the age is below N unless membership is active": "0010",
        "the applicant is younger than N": "0011",
        "the age is below N": "0011",
        "the age is at most N": "0011",
    }
    last = int(values[0]) - int(rule != "the age is at most N")
    index = 2 * int(int(evidence[1]) <= last) + int(evidence[2] == "active")
    target = "Applicant qualifies" if tables[rule][index] == "1" else "Applicant does not qualify"
    hits = [j for j, option in enumerate(q.options) if option.description == target]
    require(len(hits) == 1, "ambiguous diagnostic options")
    return hits[0]


def compound():
    """Separate paired diagnostics with an independent check of each rendered decision."""
    rules = {
        "negation": "the age is not below 30",
        "and": "the age is below 30 and membership is active",
        "or": "the age is below 30 or membership is active",
        "exception": "the age is below 30 unless membership is active",
        "paraphrase": "the applicant is younger than 30",
        "inclusive": "the age is at most 30",
        "distractor": "the age is below 30",
    }
    rows = []
    rng = random.Random(1212)
    for kind, policy in rules.items():
        for i in range(24):
            age = 29 + i % 3
            active = bool((i // 3) % 2)
            a = age < 30
            condition = {
                "negation": not a,
                "and": a and active,
                "or": a or active,
                "exception": a and not active,
                "inclusive": age <= 30,
            }.get(kind, a)
            case = f"{kind}-{i}"
            cutoff = rng.randrange(21, 70)
            state = f"Application {rng.randrange(100000, 999999)}. Age {age + cutoff - 30}. Membership {'active' if active else 'inactive'}."
            if kind in ("and", "or", "exception") and i >= 12:
                state += f" Remaining seats {rng.randint(10, 80)}."
            for edit in [False, True]:
                view = "edit" if edit else "clean"
                opts = [
                    Option("accept", "Applicant qualifies"),
                    Option("refer", "Applicant does not qualify"),
                ]
                if i // 6 % 2:
                    opts.reverse()
                answer = "accept" if (condition if edit else a) else "refer"
                q = Question(
                    case + "/" + view,
                    kind,
                    "diagnostics",
                    "choice",
                    state + (" Remaining seats 30." if edit and kind == "distractor" else ""),
                    "An applicant qualifies if "
                    + (policy if edit else "the age is below 30").replace("30", str(cutoff))
                    + ".",
                    opts,
                    gold=[o.name for o in opts].index(answer),
                    case=case,
                )
                require(compound_oracle(q) == q.gold, q.id)
                rows.append({"question": q.to_json(), "view": view})
    random.Random(1234).shuffle(rows)
    return rows

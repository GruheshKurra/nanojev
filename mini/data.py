"""Freeze inputs and audit them independently of model predictions."""

import hashlib
import random
import re
import time
import unicodedata
from collections import Counter, defaultdict

from transformers import AutoTokenizer

from mini.benchmark import PROMPTS, compound, generate, omissions, questions
from mini.protocol import require
from nanojev.format import OPT_TOKEN, TYPE_IDS, Question, QuestionTokenizer
from nanojev.typed_decisions import load_typed_decisions
from nanojev.utils import read_jsonl, write_json, write_jsonl
from pretrain.dataset import token_ids

COUNTS = {"fit": 240, "val": 30, "calibration": 30, "test": 100}


def normal(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def fingerprint(text):
    return hashlib.sha256(normal(text).encode()).hexdigest()


def spans(text):
    words = normal(text).split()
    return {" ".join(words[i : i + 13]) for i in range(len(words) - 12)}


def split(train, test, seed):
    parts = {k: [] for k in COUNTS}
    ids, states = set(), set()
    for official, items in [(False, train), (True, test)]:
        by_family = defaultdict(lambda: defaultdict(list))
        for q in items:
            require(q.id not in ids and q.case and q.qtype in TYPE_IDS, f"duplicate or invalid {q.id}")
            ids.add(q.id)
            by_family[q.family][q.case].append(q)
        require(len(by_family) == 4, "expected four workflows")
        for family, cases in sorted(by_family.items()):
            order = sorted(cases)
            require(len(order) == (100 if official else 300), f"wrong size {family}")
            random.Random(f"{seed}/{family}").shuffle(order)
            for i, case in enumerate(order):
                qs = cases[case]
                require(len(qs) == 5 and len({q.state for q in qs}) == 1, "invalid case")
                key = fingerprint(qs[0].state)
                require(key not in states and normal(qs[0].state), f"duplicate state {case}")
                states.add(key)
                part = "test" if official else "fit" if i < 240 else "val" if i < 270 else "calibration"
                parts[part].extend(qs)
    require(len({q.case for q in train + test}) == 1600, "duplicate case ids")
    for name, items in parts.items():
        require(
            {q.qtype for q in items} == set(TYPE_IDS) and {q.family for q in items} == set(by_family), name
        )
    return parts


def tokenizer(cfg):
    ref = cfg["model"]
    tok = AutoTokenizer.from_pretrained(ref["repo"], revision=ref["revision"])
    qtok = QuestionTokenizer(tok, cfg["decision"]["max_len"], strict=True)
    ids = [*token_ids(tok).values(), qtok.opt_id]
    require(
        len(set(ids)) == 5
        and all(isinstance(i, int) and 0 <= i < 50368 for i in ids)
        and tok.pad_token_id == 50283
        and tok.convert_ids_to_tokens(qtok.opt_id) == OPT_TOKEN
        and tok(OPT_TOKEN, add_special_tokens=False)["input_ids"] == [qtok.opt_id],
        "tokenizer mismatch",
    )
    return qtok


def training_rules(data):
    """Labelled training rules with explicit one-hot soft targets. The hard loss weight is zero."""
    rules = [q for q in questions(read_jsonl(data / "rules-train.jsonl")) if q.gold is not None]
    for q in rules:
        q.target = q.effective_target()
    return rules


def inputs(path, name):
    return [Question.from_json(r) for r in read_jsonl(path / f"{name}.jsonl")]


def schema(q):
    return " ".join([q.text, *(o.text() for o in q.options)])


def separate(train, held):
    """Training rules share no domain, action name, prompt, policy wording or 13-word span with any
    evaluated rule. The option definitions, closing sentence, state prefix and typo spellings are
    common to every suite by design. Reused numeric designs are counted, not excluded."""
    prompts = sorted({p for v in PROMPTS.values() for p in v}, key=len, reverse=True)

    def wording(q):
        text = q["text"].removesuffix(" Follow the definitions even if names conflict.")
        text = next((text[len(p) :] for p in prompts if text.startswith(p)), text)
        text = text.replace(q["family"], "D")
        return re.sub(r"\b[A-Z]\b", "X", re.sub(r"\d+", "N", text))

    def designs(rows):
        return {
            (r["operator"], str(r["fact"]), str(r["threshold"]), r["modifier"], r["inclusive"])
            for r in rows
            if r["view"] == "original"
        }

    def profile(rows):
        names = {o["name"] for r in rows for o in r["question"]["options"]} - {"A", "B"}
        used = {p for p in PROMPTS["train"] if any(r["question"]["text"].startswith(p) for r in rows)}
        grams = set().union(*(spans(r["question"]["text"]) | spans(r["question"]["state"]) for r in rows))
        return {
            "domains": {r["question"]["family"] for r in rows},
            "names": names,
            "prompts": used,
            "wording": {wording(r["question"]) for r in rows},
            "spans": grams,
        }

    mine, theirs = profile(train), profile(held)
    require(len(mine["prompts"]) == len(PROMPTS["train"]), "unused training prompt")
    shared = {k: sorted(mine[k] & theirs[k]) for k in mine}
    require(not any(shared.values()), f"training rules overlap evaluated rules: {shared}")
    final = [r for r in held if r["question"]["source"] == "final"]
    return {k: len(v) for k, v in mine.items()} | {
        "shared": {k: 0 for k in shared},
        "final_designs_also_in_training": len(designs(train) & designs(final)),
        "final_designs": len(designs(final)),
    }


def audit(parts):
    """Record potential boilerplate separately. A reviewer must resolve every flagged pair."""
    index = defaultdict(set)
    report = {}
    schemas = set()
    schema_owners = defaultdict(set)
    states = set()
    owners = {}
    for part, qs in parts.items():
        shared = Counter()
        state_schema = Counter()
        examples = set()
        local = defaultdict(set)
        for q in qs:
            state = fingerprint(q.state)
            require(owners.setdefault(state, part) == part, f"reused state across partitions {q.id}")
            states.add(state)
            for gram in spans(q.state):
                local[gram].add(q.case)
                state_schema.update(schema_owners.get(gram, ()))
                for previous, case in index.get(gram, ()):
                    shared[previous] += 1
                    examples.add((case, q.case))
        text = set().union(*(spans(schema(q)) for q in qs))
        schema_state = Counter()
        for gram in text:
            schema_owners[gram].add(part)
            schema_state.update({prev for prev, _ in index.get(gram, ())})
        for gram, ids in local.items():
            index[gram].update((part, k) for k in ids)
        report[part] = {
            "count": len(qs),
            "shared_schema_spans": len(text & schemas),
            "state_matches": shared,
            "state_vs_earlier_schema": state_schema,
            "schema_vs_earlier_state": schema_state,
            "review_pairs": sorted(examples),
        }
        schemas.update(text)
    return report, states, set(index) | schemas


def template_audit(rows):
    """Find near copies even when an unrelated reference or wording prefix differs."""
    patterns = Counter()
    cases = defaultdict(list)
    for r in rows:
        if r["view"] != "original":
            continue
        q = r["question"]
        patterns[(q["family"], r["operator"], r["template"])] += 1
        stripped = re.sub(r"^Reference [0-9]+\. ", "", q["state"])
        signature = fingerprint(
            f"{stripped} {r['operator']} {r['modifier']} {r['inclusive']} {r['threshold']}"
        )
        cases[signature].append(q["case"])
    require(patterns and len({k[0] for k in patterns}) == 4, "incomplete family coverage")
    return {
        "templates": [
            {"family": f, "operator": op, "template": t, "count": n}
            for (f, op, t), n in sorted(patterns.items())
        ],
        "near_duplicate_originals": [sorted(ids) for ids in cases.values() if len(ids) > 1],
    }


def check_control(qtok, cfg):
    """Compare the pinned real checkpoint with the reference on a padded fictitious input."""
    import torch
    from transformers import ModernBertForMaskedLM

    from nanojev.model import EncoderConfig, load_ettin

    src = cfg["model"]
    ref = ModernBertForMaskedLM.from_pretrained(
        src["repo"], revision=src["revision"], attn_implementation="sdpa"
    ).eval()
    mine = load_ettin(src["repo"], src["revision"]).eval()
    require(mine.cfg == EncoderConfig(**cfg["encoder"]), "unexpected production control configuration")
    batch = qtok.tokenizer(
        ["Request", "Test a fictional refund under the stated limit. " * 24],
        padding=True,
        return_tensors="pt",
    )
    x, mask = batch["input_ids"], batch["attention_mask"]
    require(x.shape[1] > mine.cfg.local_attention and (mask == 0).any(), "need long padded control fixture")
    with torch.no_grad():
        expected = ref(input_ids=x, attention_mask=mask).logits[mask.bool()]
        actual = mine(x, mask)[mask.bool()]
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    return (actual - expected).abs().max().item()


def prepare(path, cfg, check):
    from mini.corpus import cache_path, corpus

    start = time.monotonic()
    qtok = tokenizer(cfg)
    write_json(path / "parity.json", {"max_absolute_error": check_control(qtok, cfg)})
    rev = cfg["typed"]["revision"]
    parts = split(load_typed_decisions("train", rev), load_typed_decisions("test", rev), cfg["seed"])
    downloaded = time.monotonic()
    check()
    manifest = {}
    for name, qs in parts.items():
        write_jsonl(path / f"{name}.jsonl", (q.to_json() for q in qs))
        manifest[name] = sorted({q.case for q in qs})
    write_json(path / "split.json", manifest)
    templates = {}
    for name in ("dev", "cal", "final"):
        rows = generate(name, cfg["seed"], qtok)
        expected = 4800 if name == "final" else 960
        require(
            len(rows) == expected and len({r["question"]["id"] for r in rows}) == expected,
            f"invalid {name} suite",
        )
        templates[name] = template_audit(rows)
        write_jsonl(path / f"rules-{name}.jsonl", rows)
        parts["rules-" + name] = questions(rows)
        positions = defaultdict(set)
        for q in parts["rules-" + name]:
            if q.id.split("/")[-1] in ("original", "same", "reverse"):
                positions[q.case].add(tuple(qtok.encode(q)["opt_pos"]))
        require(all(len(pos) == 1 for pos in positions.values()), "unequal rule edit token lengths")
        write_jsonl(
            path / f"review-{name}.jsonl", [r for r in rows if int(r["question"]["case"].split("-")[-1]) < 10]
        )
    for name, rows in [
        ("complex", compound()),
        ("routing-cal", omissions("cal")),
        ("routing-final", omissions("final")),
    ]:
        expected = {"complex": 336, "routing-cal": 160, "routing-final": 400}
        require(
            len(rows) == expected[name] and len({r["question"]["id"] for r in rows}) == expected[name],
            f"invalid {name} suite",
        )
        write_jsonl(path / f"{name}.jsonl", rows)
        parts[name] = questions(rows)
    rows = generate("train", cfg["seed"], qtok)
    require(len(rows) == 4800 and len({r["question"]["id"] for r in rows}) == 4800, "invalid train suite")
    held = [r for name in ("dev", "cal", "final") for r in read_jsonl(path / f"rules-{name}.jsonl")]
    write_json(path / "rules-train-audit.json", separate(rows, held))
    write_jsonl(path / "rules-train.jsonl", rows)
    parts["rules-train"] = questions(rows)
    write_json(path / "templates.json", templates)
    report, states, blocked = audit(parts)
    longest = 0
    for name, qs in parts.items():
        lengths = [
            4
            + len(q.options)
            + sum(len(qtok._ids(t)) for t in [q.state, q.text, *(o.text() for o in q.options)])
            for q in qs
        ]
        report[name].update(
            max_tokens=max(lengths),
            over_limit=sum(n > qtok.max_len for n in lengths),
            types=Counter(q.qtype for q in qs),
        )
        longest = max(longest, max(lengths))
    write_json(path / "audit.json", report)
    require(
        longest <= qtok.max_len,
        f"would truncate evidence. Review audit.json and amend common limit to at least {longest}",
    )
    for qs in parts.values():
        for q in qs:
            qtok.encode(q)
    write_json(
        path / "sources.json",
        {
            "sources": [cfg["model"], cfg["typed"], *cfg["pretrain"]["sources"]],
            "use": "Research only pending rights review. No redistribution.",
            "exclusions": "No third-party weights, sealed data or paraphrase coverage in exact overlap check.",
            "marker": qtok.opt_id,
            "special": token_ids(qtok.tokenizer),
        },
    )
    audited = time.monotonic()
    times = corpus(path, cfg, qtok.tokenizer, states, blocked, check, cache_path(path, cfg))
    write_json(
        path / "prepare-timing.json",
        {"control_and_typed_load_s": downloaded - start, "audit_s": audited - downloaded, **times},
    )

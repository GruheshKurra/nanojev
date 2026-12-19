"""Typed questions: the data class, the JSON-to-question mapping and the token layout.

Layout: [CLS] state [SEP] question [SEP] [OPT] option 1 [OPT] option 2 ... [SEP]

noul gold in typed-decisions uses true/false and JevBench uses yes/no. Everything inside this repo uses
no/yes, in that order, and the mapping happens only in this file.
"""

import json
import random
from dataclasses import asdict, dataclass, field
from functools import lru_cache

import torch
from torch.utils.data import get_worker_info

# The Ettin tokenizer has 83 spare tokens, so [OPT] takes one and neither model needs an embedding resize.
OPT_TOKEN = "[unused0]"
NOUL_OPTIONS = ("no", "yes")
TYPE_IDS = {"noul": 0, "choice": 1, "score": 2}
MAX_QUESTION_TOKENS = 128
MIN_STATE_TOKENS = 32


@dataclass
class Option:
    name: str
    description: str = ""

    def text(self):
        if not self.name:
            return self.description
        return f"{self.name}: {self.description}" if self.description else self.name


@dataclass
class Question:
    id: str
    family: str
    source: str
    qtype: str
    state: str
    text: str
    options: list = field(default_factory=list)
    target: list | None = None  # soft distribution over options
    gold: int | None = None  # index of the gold option, where a hard label exists
    case: str | None = None  # questions from one state share a case, for splits and bootstrap

    gold_order: list | None = None  # reference scorer tie order
    reference_gold: dict | None = None  # original named record for independent parity

    def to_json(self):
        return asdict(self)

    @staticmethod
    def from_json(row):
        row = dict(row)
        row["options"] = [Option(**o) for o in row["options"]]
        return Question(**row)

    def effective_target(self):
        if self.target is not None:
            return self.target
        return [1.0 if i == self.gold else 0.0 for i in range(len(self.options))]


def state_to_text(state):
    if isinstance(state, str):
        return state
    return json.dumps(state, ensure_ascii=False, sort_keys=True)


def options_from_schema(qtype, criteria, labels=None):
    if qtype == "noul":
        criteria = criteria or {}
        return [Option("no", criteria.get("false", "")), Option("yes", criteria.get("true", ""))]
    if qtype == "score":
        if criteria:
            return [Option(str(i), c) for i, c in enumerate(criteria)]
        return [Option(str(label)) for label in labels]
    if criteria:
        return [Option(name, desc) for name, desc in criteria.items()]
    return [Option(str(label)) for label in labels]


def question_from_schema(qid, family, source, state, schema, labels=None, case=None):
    return Question(
        id=qid,
        family=family,
        source=source,
        qtype=schema["type"],
        state=state_to_text(state),
        text=schema["instructions"],
        options=options_from_schema(schema["type"], schema.get("criteria"), labels),
        case=case,
    )


def gold_to_target(question, probabilities):
    """Map a gold {label: probability} dict onto the question's option order."""
    if question.qtype == "noul":
        rename = {"true": "yes", "false": "no"}
        probabilities = {rename.get(k, k): v for k, v in probabilities.items()}
    return [float(probabilities[o.name]) for o in question.options]


def perturb_options(question, rng, rename=True):
    """Second view for the consistency loss, plus the permutation back to the original order.

    view.options[i] is question.options[perm[i]]. Score questions return None: reordering an ordinal scale
    changes what the question means, and RPS depends on the order.
    """
    if question.qtype == "score" or len(question.options) < 2:
        return None, None
    n = len(question.options)
    perm = list(range(n))
    while perm == list(range(n)):
        rng.shuffle(perm)
    rename = rename and question.qtype == "choice" and all(o.description for o in question.options)
    options = []
    for i, original in enumerate(perm):
        name = f"option {i + 1}" if rename else question.options[original].name
        options.append(Option(name, question.options[original].description))
    target = None if question.target is None else [question.target[j] for j in perm]
    gold = None if question.gold is None else perm.index(question.gold)
    view = Question(
        id=question.id,
        family=question.family,
        source=question.source,
        qtype=question.qtype,
        state=question.state,
        text=question.text,
        options=options,
        target=target,
        gold=gold,
        case=question.case,
    )
    return view, perm


class QuestionTokenizer:
    """Turns a question into token ids and the position of each option marker."""

    def __init__(self, tokenizer, max_len, option_budget=None, *, strict=False):
        self.strict = strict
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.option_budget = option_budget
        self.cls_id = tokenizer.cls_token_id
        self.sep_id = tokenizer.sep_token_id
        self.pad_id = tokenizer.pad_token_id
        self.opt_id = tokenizer.convert_tokens_to_ids(OPT_TOKEN)
        self._ids = lru_cache(maxsize=200_000)(self._tokenize)

    def _tokenize(self, text):
        return tuple(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def encode(self, question):
        k = len(question.options)
        question_ids = self._ids(question.text)[:MAX_QUESTION_TOKENS]
        option_ids = [self._ids(o.text()) for o in question.options]

        if self.strict:
            question_ids = self._ids(question.text)
            needed = 4 + k + len(question_ids) + sum(map(len, option_ids)) + len(self._ids(question.state))
            if k < 2 or needed > self.max_len or self.option_budget is not None:
                raise ValueError(f"{question.id}: {k} options require {needed} tokens, limit {self.max_len}")

        # E4 ablation: all options share one token budget, as in Laya. Large label sets lose text.
        if self.option_budget is not None:
            limit = max(1, self.option_budget // k)
            option_ids = [ids[:limit] for ids in option_ids]

        room = self.max_len - 4 - k - len(question_ids) - (0 if self.strict else MIN_STATE_TOKENS)
        if not self.strict and room < k:
            raise ValueError(f"{question.id}: {k} options do not fit in max_len {self.max_len}")
        if sum(len(ids) for ids in option_ids) > room:
            limit = room // k
            option_ids = [ids[:limit] for ids in option_ids]

        used = 4 + k + len(question_ids) + sum(len(ids) for ids in option_ids)
        state_ids = self._ids(question.state)[: self.max_len - used]

        input_ids = [self.cls_id, *state_ids, self.sep_id, *question_ids, self.sep_id]
        positions = []
        for ids in option_ids:
            positions.append(len(input_ids))
            input_ids.extend((self.opt_id, *ids))
        input_ids.append(self.sep_id)
        if self.strict and input_ids.count(self.opt_id) != k:
            raise ValueError("reserved option marker in input")
        return {"input_ids": input_ids, "opt_pos": positions}


def collate(questions, qtok):
    encoded = [qtok.encode(q) for q in questions]
    return collate_encoded(questions, encoded, qtok.pad_id)


def collate_encoded(questions, encoded, pad_id):
    batch = len(questions)
    length = max(len(e["input_ids"]) for e in encoded)
    k = max(len(e["opt_pos"]) for e in encoded)
    input_ids = torch.full((batch, length), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((batch, length), dtype=torch.long)
    opt_pos = torch.zeros((batch, k), dtype=torch.long)
    opt_mask = torch.zeros((batch, k), dtype=torch.bool)
    target = torch.zeros((batch, k), dtype=torch.float)
    has_soft = torch.zeros(batch, dtype=torch.bool)
    gold = torch.full((batch,), -1, dtype=torch.long)
    type_ids = torch.zeros(batch, dtype=torch.long)
    for i, (q, e) in enumerate(zip(questions, encoded)):
        n = len(e["input_ids"])
        input_ids[i, :n] = torch.tensor(e["input_ids"])
        attention_mask[i, :n] = 1
        m = len(e["opt_pos"])
        opt_pos[i, :m] = torch.tensor(e["opt_pos"])
        opt_mask[i, :m] = True
        if q.target is not None or q.gold is not None:
            target[i, :m] = torch.tensor(q.effective_target())
        has_soft[i] = q.target is not None
        gold[i] = -1 if q.gold is None else q.gold
        type_ids[i] = TYPE_IDS[q.qtype]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "opt_pos": opt_pos,
        "opt_mask": opt_mask,
        "target": target,
        "has_soft": has_soft,
        "gold": gold,
        "type_ids": type_ids,
    }


class TrainCollator:
    """Builds the main batch and, when consistency is on, a second batch of perturbed views.

    `view_index` says which main-batch row each view came from. `inverse` maps view probabilities back to the
    original option order: inverse[r, j] is the view position that holds original option j.
    """

    def __init__(self, qtok, consistency, seed, rename=True):
        self.rename = rename
        self.qtok = qtok
        self.consistency = consistency
        self.rng = random.Random(seed)
        self.worker_seed = None

    def __call__(self, questions):
        batch = collate(questions, self.qtok)
        if not self.consistency:
            return batch
        # Each worker gets a copy of this object. PyTorch's worker seed differs per worker and per epoch, so
        # reseeding from it stops workers repeating one permutation stream.
        info = get_worker_info()
        if info is not None and info.seed != self.worker_seed:
            self.worker_seed = info.seed
            self.rng = random.Random(info.seed)
        views, perms, index = [], [], []
        for i, q in enumerate(questions):
            view, perm = perturb_options(q, self.rng, self.rename)
            if view is not None:
                views.append(view)
                perms.append(perm)
                index.append(i)
        if views:
            view_batch = collate(views, self.qtok)
            k = view_batch["opt_mask"].shape[1]
            inverse = torch.arange(k).repeat(len(views), 1)
            for r, perm in enumerate(perms):
                for position, original in enumerate(perm):
                    inverse[r, original] = position
            batch["view"] = view_batch
            batch["view_index"] = torch.tensor(index)
            batch["inverse"] = inverse
        return batch

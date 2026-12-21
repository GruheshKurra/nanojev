"""Read each teacher's option probabilities from next-token log-probs over lettered options.

All synthetic questions are labelled, plus a sample of recast questions with gold labels. The gold sample is what
data.calibrate uses to fit the teacher's temperature. Unordered options are shuffled per question to cancel position bias.

Run in .venv-vllm: python -m legacy.data.teacher_label --config legacy/configs/poc.yaml
"""

import argparse
import math
import random

from nanojev.config import artifact_dir, load_config
from nanojev.format import Question
from nanojev.utils import read_jsonl, write_jsonl

# Given to any letter missing from the returned top log-probs.
FLOOR_LOGPROB = math.log(1e-4)
TOP_LOGPROBS = 20
MIN_LETTER_MASS = 0.5


def select_questions(cfg):
    from legacy.data.teacher import MAX_TEACHER_OPTIONS

    decisions = artifact_dir(cfg, "decisions")
    synthetic = [Question.from_json(r) for r in read_jsonl(decisions / "synthetic.jsonl")]
    recast = [Question.from_json(r) for r in read_jsonl(decisions / "recast.jsonl")]
    # Held-out families stay out of the calibration sample, so their gold labels cannot shape the training targets.
    holdout = set(cfg["data"]["holdout_families"])
    gold = [
        q
        for q in recast
        if q.gold is not None and len(q.options) <= MAX_TEACHER_OPTIONS and q.family not in holdout
    ]
    random.Random(cfg["seed"]).shuffle(gold)
    keep = [q for q in synthetic if len(q.options) <= MAX_TEACHER_OPTIONS]
    return keep + gold[: cfg["data"]["calibration_questions"]]


def teacher_order(q, rng):
    order = list(range(len(q.options)))
    if q.qtype != "score":
        rng.shuffle(order)
    return order


def label_with_teacher(cfg, teacher, questions):
    from vllm import SamplingParams

    from legacy.data.teacher import LETTERS, chat_prompt, decision_prompt, load_teacher

    llm = load_teacher(teacher)
    tokenizer = llm.get_tokenizer()
    letter_ids = {letter: tokenizer.encode(letter, add_special_tokens=False)[0] for letter in LETTERS}

    rng = random.Random(cfg["seed"])
    prompts, orders = [], []
    for q in questions:
        order = teacher_order(q, rng)
        orders.append(order)
        prompts.append(chat_prompt(tokenizer, decision_prompt(q, order)))

    params = SamplingParams(temperature=0.0, max_tokens=1, logprobs=TOP_LOGPROBS)
    outputs = llm.generate(prompts, params, use_tqdm=True)

    rows, rejected = [], 0
    for q, order, output in zip(questions, orders, outputs):
        returned = output.outputs[0].logprobs[0]
        log_probs = [FLOOR_LOGPROB] * len(q.options)
        seen_mass = 0.0
        for letter, original in zip(LETTERS, order):
            token = returned.get(letter_ids[letter])
            if token is not None:
                log_probs[original] = token.logprob
                seen_mass += math.exp(token.logprob)
        # If the option letters hold little of the mass, the teacher wasn't really answering. Don't invent a target.
        if seen_mass < MIN_LETTER_MASS:
            rejected += 1
            continue
        rows.append({"id": q.id, "log_probs": log_probs})
    print(
        f"rejected {rejected} of {len(questions)} questions with under {MIN_LETTER_MASS} mass on the option letters"
    )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--teacher", required=True, help="teacher name from the config")
    args = parser.parse_args()
    cfg = load_config(args.config)
    teacher = next(t for t in cfg["data"]["teachers"] if t["name"] == args.teacher)
    questions = select_questions(cfg)
    print(f"labelling {len(questions)} questions with {teacher['repo']}")
    rows = label_with_teacher(cfg, teacher, questions)
    path = artifact_dir(cfg, "decisions") / f"teacher_{teacher['name']}.jsonl"
    write_jsonl(path, rows)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

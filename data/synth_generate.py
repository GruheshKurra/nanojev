"""Generate synthetic states and typed questions with the teacher.

The four typed-decisions workflows (customer service, invoices, agent traces, security incidents) are left out on
purpose: PRD C5 excludes evaluation families from training, and the general model has to be zero-shot on them.

Run in .venv-vllm: python -m data.synth_generate --config configs/poc.yaml
"""

import argparse
import json
import random

from nanojev.config import artifact_dir, load_config
from nanojev.format import question_from_schema
from nanojev.utils import write_jsonl

FAMILIES = [
    "hospital triage notes",
    "insurance claim files",
    "loan applications",
    "job applications and CV screening",
    "contract clause review",
    "building safety inspection reports",
    "restaurant food safety reports",
    "airline disruption records",
    "warehouse stock records",
    "fleet vehicle maintenance logs",
    "school admission files",
    "academic paper peer review notes",
    "scholarship applications",
    "grant funding proposals",
    "real estate listings",
    "tenant maintenance requests",
    "energy meter readings",
    "factory quality control logs",
    "clinical trial eligibility screening",
    "pharmacy prescription checks",
    "veterinary visit notes",
    "court case summaries",
    "immigration case files",
    "customs declarations",
    "bank transaction monitoring",
    "tax filing reviews",
    "online marketplace listings",
    "social media content moderation",
    "news article fact checking",
    "software code review comments",
    "database migration plans",
    "cloud cost reports",
    "product review summaries",
    "email inbox triage for an executive",
    "meeting notes and action items",
    "project status reports",
    "travel booking requests",
    "event planning requests",
    "farm crop condition reports",
    "weather alert records",
]

PROMPT = """Write one realistic decision case about: {family}.

Return only JSON with this shape:
{{
  "state": a realistic record, either a JSON object with nested fields or a few paragraphs of text,
  "questions": {{
    "<short_name>": {{"type": "noul", "instructions": "<a statement to judge>",
                     "criteria": {{"true": "<when it holds>", "false": "<when it does not>"}}}},
    "<short_name>": {{"type": "choice", "instructions": "<a question>",
                     "criteria": {{"<label>": "<description>", "<label>": "<description>"}}}},
    "<short_name>": {{"type": "score", "instructions": "<a question>",
                     "criteria": ["<level 0 description>", "<level 1 description>", "<level 2 description>"]}}
  }}
}}

Rules:
- Write {count} questions and use all three types.
- A choice question has between {low} and {high} labels.
- A score question has between 3 and 5 ordered levels, lowest first.
- The state must not state the answers. Some answers should be genuinely uncertain.
- Make the details specific: names, amounts, dates, measurements."""


def parse_case(text, family, index):
    try:
        case = json.loads(text[text.index("{") : text.rindex("}") + 1])
    except ValueError:
        return []
    state = case.get("state")
    schemas = case.get("questions")
    if not state or not isinstance(schemas, dict):
        return []
    case_id = f"synth-{index}"
    out = []
    for name, schema in schemas.items():
        try:
            qtype, criteria = schema["type"], schema["criteria"]
            valid = (
                (qtype == "noul" and {"true", "false"} <= set(criteria))
                or (qtype == "choice" and isinstance(criteria, dict) and len(criteria) >= 2)
                or (qtype == "score" and isinstance(criteria, list) and len(criteria) >= 2)
            )
            if valid and schema["instructions"]:
                out.append(question_from_schema(f"{case_id}/{name}", family, "synthetic", state, schema, case=case_id))
        except (KeyError, TypeError):
            continue
    return out


def main():
    from vllm import SamplingParams

    from data.teacher import chat_prompt, load_teacher

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    synth = cfg["data"]["synth"]
    rng = random.Random(cfg["seed"])

    llm = load_teacher(cfg["data"]["teachers"][0])
    tokenizer = llm.get_tokenizer()
    families, prompts = [], []
    for i in range(synth["num_states"]):
        family = FAMILIES[i % len(FAMILIES)]
        families.append(family)
        user = PROMPT.format(family=family, count=rng.randint(4, 7), low=rng.randint(2, 4), high=rng.randint(5, 10))
        prompts.append(chat_prompt(tokenizer, user))

    params = SamplingParams(temperature=synth["temperature"], top_p=0.95, max_tokens=synth["max_tokens"], seed=cfg["seed"])
    outputs = llm.generate(prompts, params, use_tqdm=True)

    questions, failed = [], 0
    for i, (family, output) in enumerate(zip(families, outputs)):
        made = parse_case(output.outputs[0].text, family, i)
        failed += not made
        questions.extend(made)
    path = artifact_dir(cfg, "decisions") / "synthetic.jsonl"
    write_jsonl(path, [q.to_json() for q in questions])
    print(f"{len(questions)} questions from {len(prompts) - failed} of {len(prompts)} states, written to {path}")


if __name__ == "__main__":
    main()

"""Generate synthetic states and typed questions with the teacher.

The four typed-decisions workflows (customer service, invoices, agent traces, security incidents) are left out on
purpose: PRD C5 excludes evaluation families from training, and the general model has to be zero-shot on them.

The raw teacher answers are saved before parsing, so a parser change never needs the GPU again.

Run in .venv-vllm: python -m legacy.data.synth_generate --config legacy/configs/poc.yaml
Parse saved answers again: python -m legacy.data.synth_generate --config legacy/configs/poc.yaml --from_raw
"""

import argparse
import json
import random

from nanojev.config import artifact_dir, load_config
from nanojev.format import question_from_schema, state_to_text
from nanojev.utils import read_jsonl, write_jsonl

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

# Each prompt draws one of each, so cases from one family differ in more than their question counts.
SITUATIONS = [
    "a routine case with nothing unusual",
    "two details in the record conflict with each other",
    "an important piece of information is missing",
    "a deadline or time limit matters",
    "something went wrong earlier and is being followed up",
    "a borderline case that sits close to a rule or limit",
    "a serious case that needs quick attention",
    "a case that looks serious at first but probably is not",
    "several people are involved and they disagree",
    "a repeat of an earlier case with one important change",
    "an exception to the usual rules is being requested",
    "a small case with unusually little detail",
]
FORMS = [
    "a JSON object with nested fields",
    "a flat JSON object with short field values",
    "a JSON object that holds a list of dated entries",
    "two or three paragraphs of plain text",
    "a short message written by someone involved",
    "brief working notes in fragments, not full sentences",
]
SETTINGS = [
    "a small family-run organisation",
    "a large national organisation",
    "a public sector body",
    "a newly opened site",
    "a remote rural area",
    "a busy city centre",
    "an organisation working across several countries",
    "a charity with few staff",
]

PROMPT = """Write one realistic decision case about: {family}.
Situation: {situation}.
Setting: {setting}.

Return only JSON with this shape:
{{
  "state": a realistic record, written as {form},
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


def build_prompts(num_states, rng):
    """Returns (families, prompt texts), one per state."""
    families = [FAMILIES[i % len(FAMILIES)] for i in range(num_states)]
    prompts = [
        PROMPT.format(
            family=family,
            situation=rng.choice(SITUATIONS),
            setting=rng.choice(SETTINGS),
            form=rng.choice(FORMS),
            count=rng.randint(4, 7),
            low=rng.randint(2, 4),
            high=rng.randint(5, 10),
        )
        for family in families
    ]
    return families, prompts


def valid_criteria(qtype, criteria):
    """The teacher sometimes returns the wrong JSON shape, such as a list where noul needs an object."""
    if qtype == "score":
        return isinstance(criteria, list) and len(criteria) >= 2 and all(isinstance(c, str) for c in criteria)
    if not isinstance(criteria, dict) or not all(isinstance(c, str) for c in criteria.values()):
        return False
    if qtype == "noul":
        return {"true", "false"} <= set(criteria)
    return qtype == "choice" and len(criteria) >= 2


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
        if not isinstance(schema, dict) or not valid_criteria(schema.get("type"), schema.get("criteria")):
            continue
        instructions = schema.get("instructions")
        if isinstance(instructions, str) and instructions.strip():
            out.append(question_from_schema(f"{case_id}/{name}", family, "synthetic", state, schema, case=case_id))
    return out


def parse_all(raw):
    """Returns (questions, failed, duplicates). A state seen before is dropped, or a copy could reach both splits."""
    questions, seen, failed, duplicates = [], set(), 0, 0
    for row in raw:
        made = parse_case(row["text"], row["family"], row["index"])
        if not made:
            failed += 1
            continue
        key = " ".join(state_to_text(made[0].state).lower().split())
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        questions.extend(made)
    return questions, failed, duplicates


def generate(cfg):
    from vllm import SamplingParams

    from legacy.data.teacher import chat_prompt, load_teacher

    synth = cfg["data"]["synth"]
    families, prompts = build_prompts(synth["num_states"], random.Random(cfg["seed"]))
    llm = load_teacher(cfg["data"]["teachers"][0])
    tokenizer = llm.get_tokenizer()
    # vLLM seeds each request on its own, so one shared seed would give equal prompts equal answers.
    params = [
        SamplingParams(temperature=synth["temperature"], top_p=0.95, max_tokens=synth["max_tokens"], seed=cfg["seed"] + i)
        for i in range(len(prompts))
    ]
    outputs = llm.generate([chat_prompt(tokenizer, p) for p in prompts], params, use_tqdm=True)
    return [{"index": i, "family": f, "text": o.outputs[0].text} for i, (f, o) in enumerate(zip(families, outputs))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--from_raw", action="store_true", help="parse the saved teacher answers, with no generation")
    args = parser.parse_args()
    cfg = load_config(args.config)
    decisions = artifact_dir(cfg, "decisions")
    raw_path = decisions / "synthetic_raw.jsonl"
    if not args.from_raw:
        write_jsonl(raw_path, generate(cfg))
    raw = read_jsonl(raw_path)
    questions, failed, duplicates = parse_all(raw)
    path = decisions / "synthetic.jsonl"
    write_jsonl(path, [q.to_json() for q in questions])
    print(f"{len(raw)} states: {failed} could not be parsed, {duplicates} were duplicates and dropped")
    print(f"wrote {len(questions)} questions to {path}")


if __name__ == "__main__":
    main()

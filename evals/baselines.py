"""E0: score other people's open models on typed-decisions with this repo's scoring code.

Laya matching its reported 0.766 is what shows the scoring code is correct (Gate 0).
The baseline packages have their own requirements, opendecider needs transformers 5, so this runs in .venv-baselines.

Run: python -m evals.baselines --config configs/poc.yaml --system laya-td
"""

import argparse
import json

from datasets import load_dataset
from tqdm import tqdm

from evals.typed_decisions import score_questions
from nanojev.config import load_config, results_dir
from nanojev.format import gold_to_target, question_from_schema
from nanojev.utils import write_json

SYSTEMS = {
    "laya-td": ("laya", "convaiinnovations/laya-typed-decisions"),
    "laya": ("laya", "convaiinnovations/laya"),
    "opendecider-nano": ("opendecider", "manjunathshiva/opendecider-nano"),
}


def load_system(package, repo):
    if package == "laya":
        import laya

        agent = laya.load(repo)
        return agent.predict
    from opendecider import load

    return load(repo).system_one


def answer_to_probs(question, answer):
    if question.qtype == "noul":
        return [1 - answer["noul"], answer["noul"]]
    return gold_to_target(question, {str(k): v for k, v in answer["probabilities"].items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--system", required=True, choices=sorted(SYSTEMS))
    args = parser.parse_args()
    cfg = load_config(args.config)
    predict = load_system(*SYSTEMS[args.system])

    questions, probs = [], []
    for row in tqdm(load_dataset("LocalLLaMA/typed-decisions", "all", split="test"), desc=args.system):
        state, schemas, gold = json.loads(row["state"]), json.loads(row["questions"]), json.loads(row["gold"])
        answers = predict(state, schemas)["answers"]
        for name, schema in schemas.items():
            q = question_from_schema(f"{row['id']}/{name}", row["workflow"], "typed-decisions", state, schema, case=row["id"])
            q.target = gold_to_target(q, gold[name]["probabilities"])
            questions.append(q)
            probs.append(answer_to_probs(q, answers[name]))

    result = {"model": args.system, "repo": SYSTEMS[args.system][1], **score_questions(questions, probs)}
    write_json(results_dir(cfg) / f"baseline_{args.system}.json", result)
    print({k: result[k] for k in ("accuracy", "accuracy_95ci", "kl_from_gold", "brier", "ece")})


if __name__ == "__main__":
    main()

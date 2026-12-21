"""E0: score other people's open models on typed-decisions with this repo's scoring code.

Each baseline runs in its own environment and shares the pinned reference scorer.

Run: python -m legacy.evals.baselines --config legacy/configs/poc.yaml --system laya-td
"""

import argparse
import json
from importlib.metadata import version

from datasets import load_dataset
from tqdm import tqdm

from legacy.evals.typed_decisions import score_questions
from nanojev.config import load_config, results_dir
from nanojev.format import gold_to_target
from nanojev.scoring import SCORER_REVISION
from nanojev.typed_decisions import parse_rows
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
    for row in tqdm(
        load_dataset("LocalLLaMA/typed-decisions", "all", split="test", revision=SCORER_REVISION),
        desc=args.system,
    ):
        state, schemas = json.loads(row["state"]), json.loads(row["questions"])
        answers = predict(state, schemas)["answers"]
        for name, q in zip(schemas, parse_rows([row]), strict=True):
            questions.append(q)
            probs.append(answer_to_probs(q, answers[name]))

    package, repo = SYSTEMS[args.system]
    result = {"model": args.system, "repo": repo, "package_version": version(package)}
    result.update(score_questions(questions, probs))
    write_json(results_dir(cfg) / f"baseline_{args.system}.json", result)
    print({k: result[k] for k in ("accuracy", "accuracy_95ci", "kl_from_gold", "brier", "ece")})


if __name__ == "__main__":
    main()

"""typed-decisions test split, scored the same way as the benchmark's own scorer.

Run: python -m legacy.evals.typed_decisions --config legacy/configs/poc.yaml --name general
"""

import argparse

from legacy.evals.common import load_run
from nanojev.config import load_config, results_dir
from nanojev.metrics import bootstrap_accuracy, score_mae, summarise
from nanojev.predict import predict_probs
from nanojev.scoring import SCORER_REVISION, require_cases, typed_row, verify_ece
from nanojev.typed_decisions import load_typed_decisions
from nanojev.utils import write_json


def score_questions(questions, probs):
    require_cases(questions, 400)
    rows = [typed_row(q, p) for q, p in zip(questions, probs, strict=True)]
    result = summarise(rows)
    result["scorer_revision"] = SCORER_REVISION
    verify_ece(rows, result)
    result["accuracy_95ci"] = bootstrap_accuracy(rows, [q.case for q in questions])
    result["by_type"] = {
        t: summarise([r for r, q in zip(rows, questions) if q.qtype == t])
        for t in ("noul", "choice", "score")
    }
    result["by_workflow"] = {
        w: summarise([r for r, q in zip(rows, questions) if q.family == w])
        for w in sorted({q.family for q in questions})
    }
    score_rows = [score_mae(p, q.target) for p, q in zip(probs, questions) if q.qtype == "score"]
    result["score_mae"] = sum(score_rows) / len(score_rows) if score_rows else None
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    model, qtok, dev = load_run(cfg, args.name)
    questions = load_typed_decisions("test", SCORER_REVISION)
    probs = predict_probs(model, qtok, questions, cfg["decision"]["eval_batch_size"], dev)
    result = {"model": args.name, **score_questions(questions, probs)}
    write_json(results_dir(cfg) / f"typed_decisions_{args.name}.json", result)
    print({k: result[k] for k in ("accuracy", "accuracy_95ci", "kl_from_gold", "brier", "ece")})


if __name__ == "__main__":
    main()

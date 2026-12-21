"""Latency with 1, 10 and 50 questions per call, on the pod GPU or on CPU.

Run: python -m legacy.evals.latency --config legacy/configs/poc.yaml --name general --device cuda
"""

import argparse
import time

import numpy as np
import torch
from tqdm import tqdm

from legacy.evals.common import load_run
from nanojev.config import load_config, results_dir
from nanojev.predict import predict_probs
from nanojev.scoring import SCORER_REVISION
from nanojev.typed_decisions import load_typed_decisions
from nanojev.utils import write_json

QUESTION_COUNTS = (1, 10, 50)
REPEATS = {"cuda": 100, "cpu": 20}
WARMUP = 5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    cfg = load_config(args.config)
    model, qtok, dev = load_run(cfg, args.name, args.device)
    questions = load_typed_decisions("test", SCORER_REVISION)

    result = {"model": args.name, "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"}
    for count in QUESTION_COUNTS:
        chosen = questions[:count]
        times = []
        for i in tqdm(range(REPEATS[dev] + WARMUP), desc=f"{count} questions"):
            if dev == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            predict_probs(model, qtok, chosen, count, dev)
            if dev == "cuda":
                torch.cuda.synchronize()
            if i >= WARMUP:
                times.append(1000 * (time.perf_counter() - start))
        result[f"questions_{count}"] = {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95))}
    if dev == "cuda":
        result["peak_memory_mb"] = torch.cuda.max_memory_allocated() / 2**20
    write_json(results_dir(cfg) / f"latency_{args.name}_{dev}.json", result)
    print(result)


if __name__ == "__main__":
    main()

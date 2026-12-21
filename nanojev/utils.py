"""Seeding, JSON results and run logging."""

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def autocast(dev):
    return torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=dev == "cuda" and torch.cuda.is_bf16_supported()
    )


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        f.writelines(json.dumps(row, allow_nan=False) + "\n" for row in rows)
    tmp.replace(path)


class RunLog:
    """Writes every metric to a JSONL file, and to W&B when WANDB_API_KEY is set."""

    def __init__(self, path, run_name, cfg):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.start = time.time()
        self.wandb = None
        if os.environ.get("WANDB_API_KEY"):
            import wandb

            self.wandb = wandb.init(project="nanojev", name=run_name, config=cfg, resume="allow", id=run_name)

    def log(self, step, **metrics):
        row = {"step": step, "elapsed_s": round(time.time() - self.start, 1), **metrics}
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")
        if self.wandb:
            self.wandb.log(metrics, step=step)

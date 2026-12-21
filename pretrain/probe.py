"""E2: compare my pretrained encoder with an Ettin checkpoint on MLM loss and a GLUE subset.

The GLUE probe freezes the encoder, mean-pools its output and fits logistic regression on top.

Run: python -m pretrain.probe --config legacy/configs/poc.yaml
"""

import argparse

import numpy as np
import torch
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm
from transformers import AutoTokenizer

from nanojev.config import artifact_dir, load_config, results_dir
from nanojev.model import load_ettin, load_mlm_checkpoint
from nanojev.utils import autocast, device, set_seed, write_json
from pretrain.dataset import token_ids
from pretrain.train import validation_loss

GLUE_TASKS = {"sst2": ("sentence", None), "cola": ("sentence", None), "mrpc": ("sentence1", "sentence2")}
TRAIN_ROWS, BATCH, MAX_LENGTH = 3000, 64, 256


@torch.no_grad()
def embed(model, tokenizer, first, second, dev):
    model.eval()
    out = []
    for start in tqdm(range(0, len(first), BATCH), desc="embed", leave=False):
        args = [first[start : start + BATCH]]
        if second is not None:
            args.append(second[start : start + BATCH])
        enc = tokenizer(*args, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
        mask = enc["attention_mask"].to(dev)
        with autocast(dev):
            hidden = model.model(enc["input_ids"].to(dev), mask).float()
        pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        out.append(pooled.cpu().numpy())
    return np.concatenate(out)


def glue_accuracy(model, tokenizer, task, dev, seed):
    a, b = GLUE_TASKS[task]
    data = load_dataset("nyu-mll/glue", task)
    train = data["train"].shuffle(seed=seed).select(range(min(TRAIN_ROWS, len(data["train"]))))
    val = data["validation"]
    x_train = embed(model, tokenizer, list(train[a]), list(train[b]) if b else None, dev)
    x_val = embed(model, tokenizer, list(val[a]), list(val[b]) if b else None, dev)
    classifier = LogisticRegression(max_iter=2000, random_state=seed).fit(x_train, train["label"])
    return float(classifier.score(x_val, val["label"]))


def probe(model, tokenizer, cfg, dev):
    p = cfg["pretrain"]
    stage = p["stages"][0]
    ids = token_ids(tokenizer)
    val_path = artifact_dir(cfg, "shards") / "val.bin"
    val = validation_loss(model, val_path, stage, p, ids, cfg["seed"], dev, p["val_batches"])
    glue = {task: glue_accuracy(model, tokenizer, task, dev, cfg["seed"]) for task in GLUE_TASKS}
    return {"mlm_val_loss": val, "glue": glue, "glue_mean": float(np.mean(list(glue.values())))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    dev = device()
    tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer"])

    mine = load_mlm_checkpoint(artifact_dir(cfg, "pretrain") / "final.pt").to(dev)
    control_spec = cfg["control"]["backbone"].removeprefix("ettin:")
    repo, _, revision = control_spec.partition("@")
    control = load_ettin(repo, revision or None).to(dev)

    result = {
        "note": "The control is the checkpoint named in the config. It is only token-matched if the config pins one.",
        "control": cfg["control"]["backbone"],
        "mine": probe(mine, tokenizer, cfg, dev),
        "ettin": probe(control, tokenizer, cfg, dev),
    }
    result["glue_gap_points"] = 100 * (result["ettin"]["glue_mean"] - result["mine"]["glue_mean"])
    write_json(results_dir(cfg) / "probe.json", result)
    print(result)


if __name__ == "__main__":
    main()

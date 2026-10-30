"""Shared loading for every eval script."""

import json

from transformers import AutoTokenizer

from nanojev.config import artifact_dir, results_dir
from nanojev.format import QuestionTokenizer
from nanojev.heads import load_decision_model
from nanojev.utils import device


def load_run(cfg, name, dev=None):
    """Returns (model, question tokenizer, device) for a trained decision run."""
    dev = dev or device()
    model = load_decision_model(artifact_dir(cfg, "decision", name) / "final.pt").to(dev)
    tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    # A shared-budget run has to be measured with the same option truncation it was trained with.
    trained = json.loads((results_dir(cfg) / f"decision_{name}.json").read_text())
    budget = cfg["decision"]["shared_option_budget"] if trained["ablations"]["shared_budget"] else None
    return model, QuestionTokenizer(tokenizer, cfg["decision"]["max_len"], budget), dev

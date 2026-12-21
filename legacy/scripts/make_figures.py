"""Build the pretraining curve and the results table from JSON files in results/ only (PRD C8)."""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nanojev.config import load_config, results_dir
from nanojev.utils import read_jsonl


def pretrain_curve(results):
    rows = read_jsonl(results / "pretrain_metrics.jsonl")
    train = [(r["tokens_seen"], r["train_loss"]) for r in rows if "train_loss" in r]
    val = [(r["tokens_seen"], r["val_loss"]) for r in rows if "val_loss" in r]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(*zip(*train), color="0.7", linewidth=1)
    ax.plot(*zip(*val), color="#1f6feb", linewidth=2)
    ax.annotate("validation", val[-1], color="#1f6feb", xytext=(-60, 12), textcoords="offset points")
    ax.annotate("train", train[0], color="0.4", xytext=(10, -5), textcoords="offset points")
    ax.set_xlabel("tokens seen")
    ax.set_ylabel("MLM loss")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(results / "pretrain_curve.png", dpi=160)


def results_table(results):
    lines = [
        "| model | accuracy | 95% interval | KL | Brier | ECE | flip rate | probe failures |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for path in sorted([*results.glob("typed_decisions_*.json"), *results.glob("baseline_*.json")]):
        t = json.loads(path.read_text())
        probe_path = results / f"probes_{t['model']}.json"
        flip, failures = "not run", "not run"
        if probe_path.exists():
            probes = json.loads(probe_path.read_text())
            flip = f"{probes['options_renamed_reordered']['flip_rate']:.3f}"
            failures = f"{probes['assertions']['failures']} of 11"
        ci = t["accuracy_95ci"]
        lines.append(
            f"| {t['model']} | {t['accuracy']:.3f} | {ci['low']:.3f} to {ci['high']:.3f} | {t['kl_from_gold']:.3f} "
            f"| {t['brier']:.3f} | {t['ece']:.3f} | {flip} | {failures} |"
        )
    (results / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    results = results_dir(load_config(args.config))
    pretrain_curve(results)
    results_table(results)


if __name__ == "__main__":
    main()

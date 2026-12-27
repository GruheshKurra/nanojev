"""Rebuild the README figures from the published benchmark tables."""

import csv
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
BLUE, ORANGE, INK = "#09669a", "#b6481a", "#203142"


def rows(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def chart(title, xlabel):
    fig, ax = plt.subplots(figsize=(9, 3.75), layout="constrained")
    ax.set_title(title, loc="left", pad=12, fontsize=15, color=INK)
    ax.set_xlabel(xlabel, labelpad=9, color=INK)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=INK)
    ax.grid(axis="y", color="#dde4e9")
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, name):
    font = Path("/System/Library/Fonts/SFNS.ttf")
    if font.exists():
        for label in fig.findobj(Text):
            props = label.get_fontproperties().copy()
            props.set_file(str(font))
            label.set_fontproperties(props)
    fig.savefig(ROOT / name, dpi=220)


def validation():
    data = rows("validation.csv")
    fig, ax = chart("Agreement with the teacher", "Pretraining tokens")
    for x, arm in enumerate(["0tok", "10m", "100m", "300m", "1b", "ettin"]):
        scores = [float(r["accuracy"]) for r in data if r["run"].startswith(f"ft1-{arm}-")]
        colour = BLUE if x < 5 else ORANGE
        ax.scatter([x - .09, x, x + .09], scores, color=colour, s=38, alpha=.75)
        ax.hlines(mean(scores), x - .19, x + .19, color=INK, lw=2)
        ax.text(x, max(scores) + .012, f"{mean(scores):.1%}", ha="center", color=INK)
    ax.axvline(4.5, color="#bbc7cf", ls=":")
    ax.set_xticks(range(6), ["0", "10M", "100M", "300M", "1B", "Ettin-17M"])
    ax.set_ylim(.54, .82)
    save(fig, "agreement.png")


def policy():
    data = rows("diagnostics.csv")
    fig, ax = chart("Both answers correct on rule pairs", "Fine-tuning epoch")
    for run, name, colour, marker in [
        ("diag-1b", "nanoJev 1B", BLUE, "o"),
        ("diag-ettin", "Ettin-17M", ORANGE, "s"),
    ]:
        series = [r for r in data if r["run"] == run]
        ax.plot([int(r["epoch"]) for r in series], [float(r["policy_dev_pair"]) for r in series],
                color=colour, marker=marker, ms=4, label=name)
    ax.axhline(.25, color=INK, ls="--", lw=1)
    ax.text(1, .26, "Independent guesses (25%)", color=INK)
    ax.set_ylim(-.006, .29)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.legend(frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1, .84))
    save(fig, "rule-pairs.png")


if __name__ == "__main__":
    validation()
    policy()

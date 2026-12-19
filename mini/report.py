"""Private result summaries from sealed records. Never infer a missing score."""

import json
from statistics import mean

import matplotlib

from mini.benchmark import STABLE

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mini.protocol import FORK, arms
from mini.supervisor import lines as ledger_lines
from mini.supervisor import reconciled


def read(file):
    return json.loads(file.read_text())


def display(value):
    if value is None:
        return "undefined"
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, list):
        return ", ".join(map(display, value))
    return str(value).replace("|", "&#124;").replace("\n", " ")


def table(lines, headers, rows):
    lines.extend(["", " | ".join(headers), " | ".join(["---"] * len(headers))])
    lines.extend(" | ".join(map(display, row)) for row in rows)
    lines.append("")


def plot(path, name, xlabel, ylabel):
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path / (name + ".png"), dpi=150)
    plt.close()


def report(path, cfg, selected=None):
    stage = path.name
    lines = [
        f"# nanoJev {stage}",
        "",
        "Does pretraining change paired rule accuracy after matched specialist training?",
        "",
        (
            "The protocol in PRD v0.3 compares the same architecture with a fixed training budget. "
            "Typed Decisions measures teacher agreement. The generated policies have deterministic answers."
        ),
        "",
        (
            "Ettin supplies the control and tokenizer. PolicyBench-XF motivates the policy edits. "
            "Their reported scores are outside this comparison."
        ),
    ]
    if stage == "diagnostics":
        thresholds = read(path / "thresholds.json")
        lines += [
            "",
            "Rejection on hidden evidence and absent candidates measures detection. Rejection on valid inputs counts false rejections. Invalid answers are rejected and reported separately. Coverage has no guarantee under shift.",
        ]
        for name, results in read(path / "diagnostics.json").items():
            if name == "complex":
                table(
                    lines,
                    ["Category", "Pairs", "Both correct", "Clean", "Edit"],
                    [(k, v["groups"], v["both"], v["clean"], v["edit"]) for k, v in results.items()],
                )
                continue
            lines.extend(
                [
                    "",
                    f"## {name}",
                    f"Threshold {thresholds[name]['cutoff']:.5f}. Clean calibration coverage {thresholds[name]['coverage']:.4f} with ties included.",
                ]
            )
            for view, v in results.items():
                if view in ("clean", "original", "typo"):
                    plt.plot(
                        [r["coverage"] for r in v["curve"]], [r["error"] for r in v["curve"]], label=view
                    )
            plot(path, name + "-risk", "Coverage", "Error among accepted")
            lines.append(f"![Risk versus coverage]({name}-risk.png)")
            table(
                lines,
                [name, "Count", "Invalid", "Coverage", "Rejection", "Error among accepted"],
                [
                    (k, v["n"], v["invalid"], v["coverage"], v["rejection"], v["error"])
                    for k, v in results.items()
                ],
            )
    else:
        summarise_models(path, cfg, lines, selected)
    cost = read(path / "cost.json")
    ledger = ledger_lines(path.parent / "ledger.jsonl")
    lines.extend(
        [
            "## Cost and scope",
            "",
            (
                f"Reconciled spend at launch was USD {ledger[-1]['spent']:.2f}. "
                f"Billable time in the ledger was {reconciled(path.parent.parent)['active_hours']:.2f} hours. "
                f"At report generation the estimated GPU cost for {cost['elapsed_s']:.1f} seconds was USD {cost['estimated_gpu_usd']:.2f}. "
                f"The cumulative estimate was USD {cost['cumulative_estimate_usd']:.2f}. "
                "Consult [stage estimates](cost.json) and the [study ledger](../ledger.jsonl). Verify actual spend, storage and the stopped pod in the RunPod console."
            ),
            "",
            (
                "Intervals describe case variability for the fixed runs and four families. "
                "The single-seed curve and secondary comparisons are exploratory. "
                "A higher reversal score alone cannot establish evidence use. Check the six-decision result and withheld-input controls. "
                "Pretraining overlap in third-party weights is unknown. Do not extrapolate to larger models."
            ),
        ]
    )
    (path / "report.md").write_text("\n".join(lines) + "\n")


def summarise_models(path, cfg, lines, selected):
    from mini.evaluate import evaluation_arms

    chosen = evaluation_arms(path.name, cfg, selected)
    planned = list(arms(path.name, cfg))
    missing = [f"{label}-{seed}" for label, seed in planned if (label, seed) not in chosen]
    if missing:
        lines.extend(
            [
                "",
                "## Partial study",
                "",
                f"Unfinished arms include {', '.join(missing)}. Only matched endpoint runs contribute to effects.",
            ]
        )
    models = {f"{label}-{seed}": read(path / f"{label}-{seed}" / "metrics.json") for label, seed in chosen}
    effects = read(path / "effects.json")
    if "pair" in effects:
        if path.name == "replication":
            original = read(path.parent / "core" / "effects.json")
            table(
                lines,
                [
                    "Trajectory",
                    "Paired effect",
                    "95% interval",
                    "All-six effect",
                    "95% interval",
                    "Evidence use",
                ],
                [
                    (
                        name,
                        r["pair"]["mean"],
                        r["pair"]["ci"],
                        r["six"]["mean"],
                        r["six"]["ci"],
                        r["evidence_use"]["status"],
                    )
                    for name, r in [("1234", original), ("5678", effects)]
                ],
            )
            if original["pair"]["mean"] * effects["pair"]["mean"] < 0:
                lines.append("The estimated effects differ in direction between trajectories.")
        evidence = effects["evidence_use"]
        lines += [
            "",
            "## Paired change from initial to 25M",
            "",
            f"**Primary outcome.** Paired accuracy — {effects['interpretation']}",
            "",
            (
                f"**Chance floor.** The 25M pair score is {effects['floor']['mean']:.3f}, 95% interval "
                f"[{effects['floor']['ci'][0]:.3f}, {effects['floor']['ci'][1]:.3f}], against chance 0.25. "
                "A gain counts as rule following only when this interval lies above chance."
            ),
            "",
            "**Evidence use.** "
            + (
                "The results are consistent with better evidence use on these generated policies. "
                "Inspect shortcuts and template sensitivity before drawing a broader conclusion."
                if evidence["status"] == "consistent"
                else "No claim of improved evidence use. " + " ".join(evidence["reasons"])
            ),
            "",
            "This descriptive check requires a complete study, valid answers on the six crossed questions, primary support, a 25M pair score above chance and positive lower 95% bounds for the all-six gain and both 25M scores against each withheld-state and withheld-definition control.",
            "",
            "Positive differences favour the 25M full input. Units are proportions.",
        ]
        seeds = [s for s in cfg["seeds"] if ("25M", s) in chosen]
        lines += [
            "",
            "Matched specialist seeds in order are "
            + ", ".join(map(str, seeds))
            + ". Pair and six compare checkpoints. Input contrasts subtract the ablation from the full 25M input. Independent uniform guesses give 0.25 for pairs and 0.015625 for six.",
        ]
        endpoints = []
        for label in ("initial", "25M"):
            entries = [models[f"{label}-{seed}"]["rules"]["full"] for seed in seeds]
            for key in ("original", "edited", "pair", "six"):
                values = [entry[key] for entry in entries]
                endpoints.append((label, key, values, mean(values), [min(values), max(values)]))
        table(lines, ["Checkpoint", "Measure", "By seed", "Mean", "Range"], endpoints)
        vals = [v for v in read(path / "mlm.json") if "validation" in v]
        plt.plot(
            [v["positions"] for v in vals],
            [v["validation"] for v in vals],
            marker="o",
            label="Fixed validation masks",
        )
        plot(path, "mlm", "Positions processed", "Masked loss")
        lines += [
            "![Masked loss](mlm.png)",
            "",
            f"Processed {vals[-1]['positions']:,} positions and {sum(v.get('targets', 0) for v in read(path / 'mlm.json')):,} masked targets.",
        ]
    else:
        lines += [
            "",
            "Exploratory effects subtract the second named arm from the first. Lower Brier and reorder flip rates are better. Seed order is "
            + ", ".join(map(str, cfg["seeds"]))
            + ".",
        ]
    lines += [
        "",
        "The 95% paired intervals use 10,000 bootstrap samples. Rule groups are sampled within family. Brier differences resample complete teacher cases. Template intervals apply only to crossed rule groups. Incomplete alignments leave flip contrasts undefined.",
    ]
    table(
        lines,
        ["Outcome", "Mean", "95% interval", "Per seed", "Seed range", "Template interval"],
        [
            (k, v["mean"], v["ci"], v["per_seed"], v["seed_range"], v["template_ci"])
            for k, v in effects.items()
            if isinstance(v, dict) and "per_seed" in v
        ],
    )
    if path.name == "core":
        labels = [label for label in ("initial", "5M", "10M", "25M") if label + "-1234" in models]
        positions = dict(zip(("initial", "5M", "10M", "25M"), cfg["pretrain"]["snapshots"], strict=True))
        for k in ("pair", "six"):
            plt.plot(
                [positions[label] * 8192 for label in labels],
                [models[label + "-1234"]["rules"]["full"][k] for label in labels],
                marker="o",
                label=k,
            )
        plot(path, "curve", "Processed positions, seed 1234", "Fraction correct")
        lines += ["", "![Exploratory single-seed curve](curve.png)"]
        baseline_table(path, lines)
    for name, record in models.items():
        model_section(path, lines, name, record)


def baseline_table(path, lines):
    baselines = read(path / "baselines.json")
    fixture = baselines["fixture"]
    lines.extend(
        [
            "",
            "## Ranking controls",
            "",
            f"Rule-only refund fixture passed reversal = {fixture['reversal']}, passed all six = {fixture['all_six']}. Ranking controls report hit rates only.",
        ]
    )
    table(
        lines,
        ["Control", "Original", "Reversal", "Six", "Teacher agreement"],
        [
            (name, v["original"], v["pair"], v["six"], baselines["typed"][name])
            for name, v in baselines["rules"].items()
        ],
    )


def development_report(path, records, floor):
    pair = floor["pair"]
    lines = [
        "# Development pilot",
        "",
        "Diagnostic only. The 20-step pilot uses unit temperatures, so its calibrated column repeats raw predictions. The Ettin control is trained in full and calibrated. No final data used.",
        "",
        f"**Chance floor.** Ettin pair accuracy {pair['mean']:.3f}, 95% interval [{pair['ci'][0]:.3f}, {pair['ci'][1]:.3f}], chance {pair['chance']}. "
        + (
            "Above chance, so core may proceed after review."
            if pair["above"]
            else "Not above chance. Core is blocked until the protocol is amended."
        ),
    ]
    baseline_table(path, lines)
    for name, record in records.items():
        model_section(path, lines, name, record)
    (path / "report.md").write_text("\n".join(lines) + "\n")


def model_section(path, lines, name, record):
    lines += ["", f"## {name}"]
    full = record["rules"]["full"]
    table(
        lines,
        [
            "Input",
            "Groups",
            "Invalid answers",
            "Original",
            "Edited",
            "Pair",
            "Six",
            "Both eligible",
            "Both ineligible",
            "Edit given original",
            "Same pair",
        ],
        [
            (
                k,
                *[
                    r[key]
                    for key in (
                        "n",
                        "invalid",
                        "original",
                        "edited",
                        "pair",
                        "six",
                        "both_pass",
                        "both_fail",
                        "conditional",
                    )
                ],
                r.get("same_pair"),
            )
            for k, r in record["rules"].items()
        ],
    )
    table(
        lines,
        ["Family", "Groups", "Reversal failures", "Six failures"],
        [
            (k, r["n"], round(r["n"] * (1 - r["pair"])), round(r["n"] * (1 - r["six"])))
            for k, r in full["by_family"].items()
        ],
    )
    groups = read(path / name / "full-groups.json")
    for cause, condition in [
        ("reversal", lambda r: not r["pair"]),
        ("control despite reversal", lambda r: r["pair"] and not r["six"]),
    ]:
        cases = [case for case, v in groups.items() if condition(v)]
        lines.append(
            f"Example group IDs for {cause} failures in the private manifest include {', '.join(cases[:3]) or 'none'}."
        )
    lines += [
        "",
        "### Presentation and confidence",
        "",
        "Accuracy uses every labelled response. Flips and total variation (TV) use aligned valid pairs only. Confidence drift is the signed change in maximum probability. The hidden input has no forced target.",
    ]
    table(
        lines,
        ["View", "Clean accuracy", "Accuracy", "Aligned", "Flip", "TV", "Confidence drift"],
        [
            (
                v,
                full["original"],
                full.get(v + "_accuracy"),
                full[v + "_aligned_n"],
                full.get(v + "_flip"),
                full.get(v + "_tv"),
                full.get(v + "_confidence_delta"),
            )
            for v in (*STABLE, "same", "hidden")
        ],
    )
    lines += [
        "",
        "### Typed Decisions",
        "",
        "Accuracy measures teacher agreement. Accuracy, KL, Brier and ten-bin ECE were checked against the pinned scorer. AUROC and expected-level error are additional measures. Undefined AUROC indicates a missing class.",
    ]
    for scale, r in record["typed"].items():
        ci = r["accuracy_ci"]
        lines += [
            "",
            f"{scale} accuracy over {r['cases']} cases has a 95% case interval of [{ci['low']:.4f}, {ci['high']:.4f}].",
        ]
        splits = [("Overall", r)] + [
            (f"{kind} / {k}", v)
            for key, kind in [("by_type", "Type"), ("by_workflow", "Workflow")]
            for k, v in r[key].items()
        ]
        table(
            lines,
            [scale, "N", "Correct", "Accuracy", "KL", "Brier", "ECE", "AUROC", "Level MAE"],
            [
                (
                    k,
                    *[
                        v.get(key)
                        for key in (
                            "n",
                            "correct",
                            "accuracy",
                            "kl_from_gold",
                            "brier",
                            "ece",
                            "auroc",
                            "score_mae",
                        )
                    ],
                )
                for k, v in splits
            ],
        )
    plt.plot([0, 1], [0, 1], "k--", label="Ideal")
    for scale, scores in record["typed"].items():
        bins = scores["reliability"]
        plt.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], marker="o", label=scale)
    plot(path / name, "reliability", "Maximum probability", "Top-label accuracy")
    views = ["reorder", "neutral", "misleading", "typo", "same"]
    plt.bar(views, [full.get(k + "_tv", float("nan")) for k in views], label="Aligned probabilities")
    plot(path / name, "drift", "Change", "Mean total variation")
    families = full["by_family"]
    for key in ("pair", "six"):
        plt.plot(list(families), [r[key] for r in families.values()], marker="o", label=key)
    plt.xticks(rotation=15, ha="right")
    plot(path / name, "families", "Rule family", "Fraction correct")
    history = read(path / name / "history.json")
    vals = [r for r in history if "val" in r]
    plt.plot([r["step"] for r in vals], [r["val"]["accuracy"] for r in vals], label="Validation")
    plot(path / name, "validation", "Decision update", "Teacher agreement")
    measured = history[FORK:] if path.name == "rlcd" else history
    lines += [
        "",
        f"Measured {len(measured)} updates, {sum(r['sequences'] for r in measured):,} sequences and {sum(r['seconds'] for r in measured):.2f} update seconds. Validation took {sum(r.get('eval_seconds', 0) for r in measured):.2f} seconds.",
    ]
    if path.name == "rlcd":
        variances = [r["aux_logit_gradient_variance"] for r in measured if "aux_logit_gradient_variance" in r]
        lines += [
            "",
            f"Mean reward {mean(r['reward'] for r in measured):.5g}. Mean auxiliary logit gradient variance {mean(variances):.5g} across {len(variances)} probes.",
        ]
    for image in ("reliability", "drift", "families", "validation"):
        lines += ["", f"![{image}]({name}/{image}.png)"]

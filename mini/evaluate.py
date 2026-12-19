"""Freeze all arms together before opening a final suite and persist each prediction exactly once."""

import json
import time
from collections import defaultdict

import torch
from tqdm import tqdm

from mini import baselines
from mini.benchmark import CROSS, questions
from mini.data import inputs
from mini.metrics import (
    above_chance,
    aggregate,
    comparison,
    diagnostic,
    evidence_use,
    groups,
    probability,
    threshold,
    typed,
    verdict,
)
from mini.protocol import arms, checksum, require
from nanojev.format import TYPE_IDS
from nanojev.heads import load_decision_model
from nanojev.predict import predict_logits
from nanojev.utils import read_jsonl, write_json, write_jsonl

FORMATS = ("full", "no_names", "no_definitions", "no_state")


def predict(model, qtok, items, bs, check, allow_failures=False):
    logits = []
    for start in range(0, len(items), bs * 16):
        check()
        logits.extend(
            predict_logits(
                model, qtok, items[start : start + bs * 16], bs, "cuda", allow_failures=allow_failures
            )
        )
    for q, z in zip(items, logits, strict=True):
        temp = float(model.temperature[TYPE_IDS[q.qtype]])
        require(0 < temp < float("inf"), "invalid temperature")
        if allow_failures and (
            z is None or z.shape != (len(q.options),) or not torch.isfinite(z / temp).all()
        ):
            yield {"id": q.id, "raw": None, "calibrated": None, "failed": True}
            continue
        z = z.float()
        yield {
            "id": q.id,
            "raw": torch.softmax(z, -1).tolist(),
            "calibrated": torch.softmax(z / temp, -1).tolist(),
        }


def freeze(file, record):
    if file.exists():
        require(json.loads(file.read_text()) == record, "frozen inputs changed")
    else:
        write_json(file, record)


def score_once(out, name, items, model, qtok, bs, check, *, pilot=False):
    dest = out / (name + ".jsonl")
    seal = out / (name + ".sha256")
    allow_failures = name in (*FORMATS, "routing", "complex")
    if not seal.exists():
        # Interruption after touching a final set requires an invalidation review.
        # The locked development pilot may resume after an incomplete write.
        mode = "a" if pilot and out.parent.name == "feasibility" else "x"
        with (out / (name + ".opened")).open(mode) as marker:
            marker.write(str(time.time()) + "\n")
        write_jsonl(dest, predict(model, qtok, items, bs, check, allow_failures))
        seal.write_text(checksum(dest))
    require(checksum(dest) == seal.read_text(), "changed predictions")
    saved = read_jsonl(dest)
    require(
        len({r["id"] for r in saved}) == len(items) and [r["id"] for r in saved] == [q.id for q in items],
        "missing predictions",
    )
    for q, r in zip(items, saved, strict=True):
        if r.get("failed"):
            require(allow_failures and r["raw"] is None and r["calibrated"] is None, "invalid failure record")
        else:
            for k in ("raw", "calibrated"):
                require(isinstance(r[k], list), "invalid saved prediction")
                probability(r[k], len(q.options))
    return {k: {r["id"]: r[k] for r in saved} for k in ("raw", "calibrated")}


def score_model(weights, td, rules, bs, qtok, check, *, pilot=False):
    check()
    model = load_decision_model(weights).cuda().eval()
    out = weights.parent
    crossed = [r for r in rules if r["view"] in CROSS]
    result = {"typed": {}, "rules": {}}
    scores = {}
    for scale, pred in score_once(out, "typed", td, model, qtok, bs, check, pilot=pilot).items():
        scores[scale] = {}
        result["typed"][scale] = typed(td, pred, 120 if pilot else 400, case_scores=scores[scale])
    write_json(out / "brier-cases.json", scores)
    for fmt in FORMATS:
        batch = questions(rules) if fmt == "full" else questions(crossed, fmt)
        pred = score_once(out, fmt, batch, model, qtok, bs, check, pilot=pilot)["calibrated"]
        grouped = groups(rules, pred, full=fmt == "full")
        require(len(grouped) == (80 if pilot else 400), "incomplete rule suite")
        write_json(out / f"{fmt}-groups.json", grouped)
        result["rules"][fmt] = aggregate(grouped)
    write_json(out / "metrics.json", result)
    return result


def controls(source, out, rules, td):
    items = questions(rules)
    stats = {}
    for name, idx in baselines.rank(source, items).items():
        answers = {q.id: i for q, i in zip(items, idx, strict=True)}
        stats[name] = aggregate(groups(rules, answers, baseline=True))
        write_json(out / f"baseline-{name}.json", answers)
    write_json(
        out / "baselines.json",
        {"rules": stats, "typed": baselines.controls(source, td), "fixture": baselines.refund_fixture()},
    )


def development(path, cfg, qtok, check):
    """Exercise the complete scoring and reporting path on development data only."""
    from mini.report import development_report

    data = path.parent / "prepare"
    name = "initial-1234"
    weights = path / name / "latest.pt"
    control = path / f"ettin-{cfg['seeds'][0]}" / "final.pt"
    freeze(
        path / "pilot-lock.json",
        {
            "weights": checksum(weights),
            "control": checksum(control),
            "rules": checksum(data / "rules-dev.jsonl"),
            "val": checksum(data / "val.jsonl"),
        },
    )
    td = inputs(data, "val")
    rules = read_jsonl(data / "rules-dev.jsonl")
    require(len(rules) == 960 and len(td) == 600, "incomplete development suite")
    controls(path, path, rules, td)
    bs = cfg["decision"]["eval_batch_size"]
    result = score_model(weights, td, rules, bs, qtok, check, pilot=True)
    reference = score_model(control, td, rules, bs, qtok, check, pilot=True)
    groups_seen = json.loads((control.parent / "full-groups.json").read_text())
    floor = {key: above_chance([groups_seen], key) for key in ("pair", "six")}
    write_json(path / "floor.json", {**floor["pair"], "six": floor["six"], "model": control.parent.name})
    development_report(path, {name: result, control.parent.name: reference}, floor)


def evaluation_arms(stage, cfg, selected):
    planned = list(arms(stage, cfg))
    if selected is None:
        return planned
    require(
        stage in ("core", "replication")
        and 2 <= len(selected) < len(planned)
        and selected == planned[: len(selected)],
        "invalid partial selection",
    )
    return selected


def final(path, cfg, qtok, check, selected=None):
    data = path.parent / "prepare"
    chosen = evaluation_arms(path.name, cfg, selected)
    runs = {f"{label}-{seed}": path / f"{label}-{seed}" / "final.pt" for label, seed in chosen}
    require(runs, "no arms")
    freeze(
        path / "lock.json",
        {
            "models": {k: checksum(v) for k, v in runs.items()},
            "analysis": cfg["analysis"],
            "protocol": checksum(path / "inputs.json"),
            "data": checksum(data / "complete.json"),
            "replication": cfg["trajectories"],
            "seeds": cfg["seeds"],
            "primary": "forced reversal pair",
            "control_formats": list(FORMATS),
        },
    )
    td = inputs(data, "test")
    rules = read_jsonl(data / "rules-final.jsonl")
    require(len(rules) == 4800 and len(td) == 2000, "incomplete suite")
    if path.name == "core" and not (path / "controls-lock.json").exists():
        with (path / "baselines.opened").open("x") as marker:
            marker.write(str(time.time()))
        controls(path.parent / "feasibility", path, rules, td)
        write_json(path / "controls-lock.json", {f.name: checksum(f) for f in path.glob("baseline*.json")})
    if path.name == "core":
        hashes = read(path / "controls-lock.json")
        require(
            len(hashes) == 5 and all(checksum(path / name) == h for name, h in hashes.items()),
            "changed control outputs",
        )
    bs = cfg["decision"]["eval_batch_size"]
    for weights in tqdm(runs.values(), desc="locked models"):
        score_model(weights, td, rules, bs, qtok, check)
    analyse(path, cfg, chosen)


def read(path):
    return json.loads(path.read_text())


def analyse(path, cfg, chosen):
    seeds = cfg["seeds"]
    if path.name in ("core", "replication"):
        seeds = [s for s in seeds if ("25M", s) in chosen]

    def sets(base, label, fmt="full"):
        return [read(base / f"{label}-{s}" / f"{fmt}-groups.json") for s in seeds]

    results = {}
    if path.name in ("core", "replication"):
        first, last = sets(path, "initial"), sets(path, "25M")
        controls = {fmt: sets(path, "25M", fmt) for fmt in FORMATS[1:]}
        for k in ("pair", "six"):
            results[k] = comparison(first, last, k)
            for fmt, withheld in controls.items():
                results[k + "-vs-" + fmt] = comparison(withheld, last, k)
        results["floor"] = above_chance(last, "pair")
        results["interpretation"] = (
            verdict(results["pair"], results["floor"])
            if seeds == cfg["seeds"]
            else "Partial comparison. No three-seed verdict."
        )
        results["evidence_use"] = evidence_use(
            results,
            complete=chosen == list(arms(path.name, cfg)),
            valid_responses=all(
                group.get("invalid_cross") == 0
                for run in first + last + controls["no_state"] + controls["no_definitions"]
                for group in run.values()
            ),
        )
    else:
        labels = ["paired", "kl"] if path.name == "consistency" else ["direct", "reinforce"]
        parent = path.parent / "core"
        for a, b in [("25M", label) for label in labels] + [tuple(labels)]:
            base = parent if a == "25M" else path
            for k in ["pair", "six", "reorder_flip", "original"]:
                results[f"{b}-vs-{a}-{k}"] = comparison(sets(base, a), sets(path, b), k)
            for scale in ["raw", "calibrated"]:

                def brier(directory, label, scale=scale):
                    return [read(directory / f"{label}-{s}" / "brier-cases.json")[scale] for s in seeds]

                results[f"{b}-vs-{a}-{scale}-brier"] = comparison(brier(base, a), brier(path, b), "brier")
    write_json(path / "effects.json", results)


def diagnostics(path, cfg, qtok, check):
    """Use the prespecified first 25M arm and reuse its core final predictions."""
    core = path.parent / "core" / "25M-1234"
    data = path.parent / "prepare"
    model = load_decision_model(core / "final.pt").cuda().eval()
    bs = cfg["decision"]["eval_batch_size"]
    rules = read_jsonl(data / "rules-cal.jsonl")
    routing = read_jsonl(data / "routing-cal.jsonl")
    locked = {"model_sha256": checksum(core / "final.pt"), "data_sha256": checksum(data / "complete.json")}
    for name, rows, v in [("rules", rules, "original"), ("routing", routing, "clean")]:
        clean = questions([r for r in rows if r["view"] == v])
        require(len(clean) == 80, "missing calibration groups")
        scores = [max(r["calibrated"]) for r in predict(model, qtok, clean, bs, check)]
        cutoff = threshold(scores, cfg["analysis"]["coverage"])
        locked[name] = {"cutoff": cutoff, "coverage": sum(s >= cutoff for s in scores) / 80}
    freeze(path / "thresholds.json", locked)
    results = {}
    for name, file in [("rules", "rules-final"), ("routing", "routing-final"), ("complex", "complex")]:
        rows = read_jsonl(data / f"{file}.jsonl")
        if name == "rules":
            require((core / "full.sha256").is_file(), "missing core seal")
            pred = score_once(core, "full", questions(rows), model, qtok, bs, check)["calibrated"]
        else:
            pred = score_once(path, name, questions(rows), model, qtok, bs, check)["calibrated"]
        if name == "complex":
            bucket = defaultdict(dict)
            for r in rows:
                q = r["question"]
                p = pred[q["id"]]
                bucket[q["case"]][r["view"]] = p is not None and p.index(max(p)) == q["gold"]
            results[name] = {}
            for kind in sorted({r["question"]["family"] for r in rows}):
                pairs = [v for case, v in bucket.items() if case.startswith(kind + "-")]
                results[name][kind] = {
                    "groups": len(pairs),
                    "both": sum(v["clean"] and v["edit"] for v in pairs) / len(pairs),
                    "clean": sum(v["clean"] for v in pairs) / len(pairs),
                    "edit": sum(v["edit"] for v in pairs) / len(pairs),
                }
        else:
            results[name] = diagnostic(rows, pred, locked[name]["cutoff"])
    write_json(path / "diagnostics.json", results)

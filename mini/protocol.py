"""Pure study plan, identities and budget arithmetic. No model imports."""

import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

RESULTS = Path("/workspace/nanojev-results/mini")
STAGES = {
    "prepare": 5,
    "feasibility": 5,
    "core": 10,
    "replication": 15,
    "diagnostics": 20,
    "consistency": 20,
    "rlcd": 20,
}
PARENT = dict(zip(list(STAGES)[1:], STAGES))
# RLCD is an independent branch of the supervised model. Never load a consistency model.
LABELS = {0: "initial", 611: "5M", 1221: "10M", 3052: "25M"}
# Each decision run trains three epochs over 4,800 Typed Decisions questions and 4,400
# labelled training rules at batch 16. RLCD branches after two epochs.
RULE_TRAIN = 4400
RUN = 1725
EPOCH = RUN // 3
FORK = 2 * EPOCH


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(cfg):
    require(cfg["study"] == "mini" and cfg["version"] == "0.3" and cfg["ceilings"] == STAGES, "unknown study")
    require(Path(cfg["root"]) == RESULTS, "use the shared, revision-independent mini results directory")
    require(
        cfg["typed"]["revision"] == "46f05ba64c502a7b9a12ce44be2c9053ab52d62f",
        "dataset and reference scorer revision differ",
    )
    p, d = cfg["pretrain"], cfg["decision"]
    require(
        cfg["seed"] == 1234 and cfg["trajectories"] == [1234, 5678] and cfg["seeds"] == [1234, 2345, 3456],
        "seed drift",
    )
    require(
        p["snapshots"] == list(LABELS)
        and (p["context"], p["batch_size"], p["val_tokens"]) == (256, 32, 200000),
        "MLM drift",
    )
    require(
        0 < p["microbatch"] <= 32 and 32 % p["microbatch"] == 0 and p["train_tokens"] >= 25000000,
        "invalid batch or corpus",
    )
    require((d["batch_size"], d["epochs"]) == (16, 3) and 512 <= d["max_len"] <= 7999, "decision drift")
    require(cfg["analysis"] == {"resamples": 10000, "useful_gain": 0.05, "coverage": 0.8}, "analysis drift")
    require(
        "data" not in cfg and "teachers" not in cfg and cfg["typed"]["repo"] == "LocalLLaMA/typed-decisions",
        "mini excludes teachers",
    )
    require(
        cfg["encoder"]
        == {"hidden_size": 256, "intermediate_size": 384, "num_hidden_layers": 7, "num_attention_heads": 4}
        and cfg["model"]["repo"] == "jhu-clsp/ettin-encoder-17m",
        "unsupported model",
    )
    require(
        [(s["repo"], s["config"]) for s in p["sources"]]
        == [("HuggingFaceFW/fineweb-edu", "default"), ("wikimedia/wikipedia", "20231101.en")],
        "unsupported corpus",
    )
    require(
        p["mask_prob"] == 0.3 and p["train_tokens"] == 25000000 and d["eval_batch_size"] > 0,
        "invalid mini budget",
    )
    require(
        (p["lr"], p["weight_decay"], p["grad_clip"], p["warmup_frac"], p["decay_frac"], p["final_lr_frac"])
        == (0.0003, 0.1, 1.0, 0.02, 0.2, 0.02),
        "MLM schedule drift",
    )
    require(
        (d["lr"], d["weight_decay"], d["grad_clip"], d["warmup_frac"]) == (0.00005, 0.01, 1.0, 0.05),
        "decision schedule drift",
    )
    require(
        d["losses"]
        == {
            "soft_weight": 1.0,
            "hard_weight": 0.0,
            "rps_weight": 1.0,
            "consistency_weight": 0.5,
            "rlcd_sigma": 1.0,
            "rlcd_samples": 8,
        }
        and d["auxiliary_weight"] == 0.2,
        "decision objective drift",
    )
    require([s["weight"] for s in p["sources"]] == [0.9, 0.1], "wrong mixture")
    for src in [cfg["model"], cfg["typed"], *p["sources"]]:
        require(re.fullmatch("[a-f0-9]{40}", src["revision"]) and src["licence"], "unversioned source")


def arms(stage, cfg):
    seeds = cfg["seeds"]
    if stage == "feasibility":
        # Pretrained Ettin trained in full shows whether the rule suite is above chance at all.
        yield "ettin", seeds[0]
    if stage in ("core", "replication"):
        for seed in seeds:
            for label in ["initial", "25M"] + (["ettin"] if stage == "core" and seed == seeds[0] else []):
                yield label, seed
        if stage == "core":
            yield "5M", seeds[0]
            yield "10M", seeds[0]
    if stage in ("consistency", "rlcd"):
        for seed in seeds:
            for label in ["paired", "kl"] if stage == "consistency" else ["direct", "reinforce"]:
                yield label, seed


def plan(stage, cfg):
    runs = list(arms(stage, cfg))
    return {
        "stage": stage,
        "requires": PARENT.get(stage),
        "cumulative_limit_usd": STAGES[stage],
        "mlm_positions": {"feasibility": 200, "core": 2852, "replication": 3052}.get(stage, 0) * 8192,
        "decision_updates": len(runs) * (RUN - FORK if stage == "rlcd" else RUN),
        "arms": runs,
        "discarded_mlm_positions": 8192 if stage == "feasibility" else 0,
        "diagnostic_updates": 20 if stage == "feasibility" else 0,
    }


def forecast(job, rate, spent, storage, overhead_s, positions_s=0, update_s=0, evaluation_s=0):
    """Overhead includes setup, checkpoint I/O, idle allowance, retries and shutdown margin."""
    require(
        all(
            math.isfinite(v) and v >= 0
            for v in (rate, spent, storage, overhead_s, positions_s, update_s, evaluation_s)
        )
        and rate > 0
        and overhead_s > 0,
        "invalid price, duration or spend",
    )
    positions = job["mlm_positions"] + job["discarded_mlm_positions"]
    require(not positions or positions_s > 0, "supply measured throughput or feasibility estimate")
    require(job["stage"] == "prepare" or evaluation_s > 0, "missing evaluation timing")
    steps = job["decision_updates"] + job["diagnostic_updates"]
    require(not steps or (update_s > 0 and evaluation_s > 0), "missing training or evaluation timing")
    seconds = overhead_s + evaluation_s + steps * update_s
    if positions:
        seconds += positions / positions_s
    return {"seconds": seconds, "cumulative_usd": spent + 1.2 * (seconds * rate / 3600 + storage)}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def checksum(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# Only code that can change a result. Documents, tests, scripts and legacy-only folders stay out,
# so a fix there never moves the study to a new directory.
SOURCES = ("mini", "nanojev", "decision", "pretrain")


def identity(cfg):
    files = [Path("uv.lock"), Path("pyproject.toml")]
    for directory in SOURCES:
        files.extend(sorted(Path(directory).glob("*.py")))
    require(not any(p.is_symlink() for p in files), "unexpected symlink")
    # Content, not the commit: a commit that only touches documents keeps the same study.
    return {"source": digest({str(p): checksum(p) for p in files}), "config": cfg}


def revision():
    """Recorded in the ledger for provenance. Never part of the study identity."""
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def outputs(path):
    require(not any(p.is_symlink() for p in path.rglob("*")), "symlink in stage")
    return {
        str(p.relative_to(path)): checksum(p)
        for p in sorted(path.rglob("*"))
        if p.is_file() and p != path / "complete.json" and not p.name.endswith(".tmp")
    }


def verify(path, expected):
    require(not path.is_symlink(), "linked parent stage")
    record = json.loads((path / "complete.json").read_text())
    require(
        record["inputs"] == expected and record["outputs"] and record["outputs"] == outputs(path),
        f"changed or incomplete stage {path}",
    )
    return checksum(path / "complete.json")


def verify_chain(root, through, study=None):
    """Check source, resolved config, full completion and every transitive input hash."""
    require(through in STAGES, "unknown target")
    if study is None:
        saved = json.loads((root / "prepare" / "inputs.json").read_text())["study"]
        validate(saved["config"])
        study = identity(saved["config"])
    require(root.name == digest(study), "wrong study directory or changed checkout")
    parents = {}
    for name in STAGES:
        path = root / name
        expected = {"study": study, "stage": name, "parents": parents.copy()}
        require(not (path / "partial.json").exists(), "partial studies are closed to extensions")
        parents[name] = verify(path, expected)
        if name == through:
            break
    return parents


def selected_arms(path, cfg, partial):
    """Closing an interrupted study freezes the full completed prefix, never a hand-picked subset."""
    runs = list(arms(path.name, cfg))
    manifest = path / "partial.json"
    if not partial:
        require(not manifest.exists(), "already closed to further training")
        return None
    require(path.name in ("core", "replication"), "only core or replication can close partially")
    require(manifest.exists() or not (path / "lock.json").exists(), "evaluation already locked")
    ready = [r for r in runs if (path / f"{r[0]}-{r[1]}" / "trained.json").is_file()]
    require(
        2 <= len(ready) < len(runs) and ready == runs[: len(ready)],
        "need an incomplete prefix including both endpoints",
    )
    if manifest.exists():
        require(json.loads(manifest.read_text()) == [list(r) for r in ready], "partial selection changed")
    return ready

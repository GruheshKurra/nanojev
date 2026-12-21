"""Check the legacy runner's ordered stage history. Never imported by the mini path."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import yaml


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(config):
    # Include the actual working tree, including any uncommitted legacy changes.
    paths = [Path("pyproject.toml"), Path("uv.lock"), Path("legacy/scripts/run_all.sh")]
    for folder in ("nanojev", "pretrain", "legacy/data", "decision", "legacy/evals", "legacy/scripts"):
        paths.extend(p for p in sorted(Path(folder).glob("*.py")) if not p.name.startswith("mini_"))
    sources = {str(p): digest(p) for p in paths}
    return {
        "sources": hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest(),
        "config": digest(config),
    }


ABLATIONS = ("control_no_consistency", "control_no_rlcd", "control_hard_only", "control_shared_budget")
TRAINING = {"train_control": "control", "train_general": "general", "td_finetune": "td", "td_finetune_control": "control_td"}


def runs(stage):
    """(training runs, evaluated runs) for a stage."""
    if stage == "ablations":
        return ABLATIONS, ABLATIONS
    if stage in TRAINING:
        return (TRAINING[stage],), ()
    if stage.startswith("eval_"):
        return (), (stage.removeprefix("eval_"),)
    return (), ()


def owned(stage, cfg):
    """Every path a stage may write, so a crashed or failed attempt can rerun in place."""
    root, results = (Path(cfg["paths"][key]) for key in ("root", "results"))
    if stage == "tokenize_shards":
        return [root / "shards"]
    if stage == "throughput":
        return [*outputs(stage, cfg, False), root / "throughput"]
    if stage == "pretrain":
        return [results / "pretrain_final.json", results / "pretrain_metrics.jsonl", root / "pretrain"]
    trained, evaluated = runs(stage)
    if not trained and not evaluated:
        return outputs(stage, cfg, False)
    paths = []
    for name in trained:
        paths += [results / f"decision_{name}.json", results / f"decision_{name}.jsonl", root / "decision" / name]
    for name in evaluated:
        paths += [results / f"{kind}_{name}.json" for kind in ("typed_decisions", "probes", "jevbench", "general")]
        paths += [results / f"latency_{name}_{dev}.json" for dev in ("cuda", "cpu")]
        paths += sorted((root / "jevbench").glob(f"{name}-*"))
    return paths


def belongs(path, paths):
    return any(path in (p, p.with_name(p.name + ".tmp")) or p in path.parents for p in paths)


def outputs(stage, cfg, skipped):
    """Exact required outputs, including run-specific artefacts used by later stages."""
    root, results = (Path(cfg["paths"][key]) for key in ("root", "results"))
    data = root / "decisions"
    if skipped:
        if stage != "baseline_opendecider":
            raise ValueError(f"cannot skip {stage}")
        return []
    fixed = {
        "throughput": [results / "throughput.json", results / "throughput_metrics.jsonl"],
        "recast": [data / "recast.jsonl"],
        "synth_generate": [data / "synthetic_raw.jsonl", data / "synthetic.jsonl"],
        "teacher_label": [data / f"teacher_{t['name']}.jsonl" for t in cfg["data"]["teachers"]],
        "calibrate": [data / "soft_labels.jsonl", results / "teacher_calibration.json"],
        "build_train": [
            data / "train.jsonl",
            data / "val.jsonl",
            data / "holdout.jsonl",
            results / "decision_data.json",
        ],
        "contamination": [results / "contamination.json"],
        "probe": [results / "probe.json"],
        "baseline_laya_td": [results / "baseline_laya-td.json"],
        "baseline_opendecider": [results / "baseline_opendecider-nano.json"],
        "report": [results / "pretrain_curve.png", results / "summary.md"],
    }
    if stage in fixed:
        return fixed[stage]
    if stage.startswith("gate_"):
        return [results / f"gate_{stage[-1].upper()}.json"]
    if stage == "tokenize_shards":
        shards = root / "shards"
        done = shards / "done.json"
        manifest = json.loads(done.read_text())
        parts = [shards / f"train_{i:05d}.bin" for i in range(manifest["train_shards"])]
        val = shards / "val.bin"
        p = cfg["pretrain"]
        if (
            not parts
            or manifest["train_tokens"] < sum(s["tokens"] for s in p["stages"])
            or sum(f.stat().st_size for f in parts) != 2 * manifest["train_tokens"]
            or manifest["val_tokens"] != p["val_tokens"]
            or val.stat().st_size != 2 * p["val_tokens"]
        ):
            raise ValueError("incomplete legacy shards")
        return [done, val, *parts]
    if stage == "pretrain":
        run = root / "pretrain"
        p = cfg["pretrain"]
        stride = p["snapshot_every_tokens"]
        tokens = sum(s["tokens"] for s in p["stages"])
        return [
            results / "pretrain_final.json",
            results / "pretrain_metrics.jsonl",
            run / "latest.pt",
            run / "final.pt",
            *(run / f"tokens_{t}.pt" for t in range(stride, tokens + 1, stride)),
        ]

    def training(name):
        run = root / "decision" / name
        return [
            results / f"decision_{name}.json",
            results / f"decision_{name}.jsonl",
            run / "final.pt",
            run / "best.pt",
            *run.glob("latest.pt"),
        ]

    def evaluation(name):
        return [results / f"typed_decisions_{name}.json", results / f"probes_{name}.json"]

    if stage == "ablations":
        return [p for name in ABLATIONS for p in training(name) + evaluation(name)]
    if stage in TRAINING:
        return training(TRAINING[stage])
    if stage.startswith("eval_"):
        name = stage.removeprefix("eval_")
        files = evaluation(name)
        if name in ("control", "general"):
            summary = results / f"jevbench_{name}.json"
            raw = Path(json.loads(summary.read_text())["runner_output"])
            if raw.parent != root / "jevbench" or not raw.name.startswith(name + "-"):
                raise ValueError("unexpected JevBench run directory")
            files += [
                summary,
                results / f"general_{name}.json",
                results / f"latency_{name}_cuda.json",
                results / f"latency_{name}_cpu.json",
                *(raw / f"{tier}-results.jsonl" for tier in ("easy", "hard", "original")),
            ]
            files.extend(p for p in raw.rglob("*") if p.is_file() and p not in files)
        return files
    raise ValueError(f"no output contract for {stage}")


def verify(config, stage=None, parent=None, skipped=False):
    """Check the sealed prefix. A file is rehashed only when its size or mtime differs from its seal.

    Unsealed files are allowed only if they belong to the next stage, which then reruns or resumes in place.
    """
    cfg = yaml.safe_load(config.read_text())
    root, results = (Path(cfg["paths"][key]) for key in ("root", "results"))
    markers = root / "stage_done_v3"
    stages = re.findall(r'^stage "([a-z0-9_]+)" ', Path("legacy/scripts/run_all.sh").read_text(), re.MULTILINE)
    if not stages or len(stages) != len(set(stages)):
        raise ValueError("invalid legacy stage list")
    source = identity(config)
    tip = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
    inventory = set()
    for folder in (root, results):
        if folder.is_symlink():
            raise ValueError(f"unsafe output directory {folder}")
        for path in folder.rglob("*"):
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise ValueError(f"unsafe output {path}")
            if path.is_file():
                inventory.add(path)

    count = 0
    optional = "pending"
    new = None
    current = None
    for name in stages:
        marker = markers / f"{name}.json"
        creating = name == stage
        inventory.discard(marker.with_suffix(".tmp"))
        if creating:
            if marker.exists() or parent != tip:
                raise ValueError(f"unexpected source, config or parent for {name}")
            prior = {}
        elif marker in inventory:
            prior = json.loads(marker.read_text())
            inventory.remove(marker)
        else:
            current = name
            break
        omit = skipped if creating else prior["skipped"]
        if name == "baseline_opendecider":
            optional = "skipped" if omit else "complete"
        paths = outputs(name, cfg, omit)
        if not paths and not omit:
            raise ValueError(f"empty output contract for {name}")
        for path in paths:
            if path not in inventory or path.stat().st_size == 0:
                raise ValueError(f"missing or empty stage output {path}")
        # Leftovers of earlier attempts, such as an old JevBench run folder, are sealed with the stage.
        own = owned(name, cfg)
        extra = {path for path in inventory if belongs(path, own)}
        files = {}
        for path in sorted({*paths, *extra}):
            inventory.remove(path)
            info = path.stat()
            key = str(path)
            old = prior.get("files", {}).get(key)
            same = old and (old["bytes"], old["mtime_ns"]) == (info.st_size, info.st_mtime_ns)
            value = old["sha256"] if same else digest(path)
            files[key] = {"sha256": value, "bytes": info.st_size, "mtime_ns": info.st_mtime_ns}
        record = {**source, "parent": tip, "stage": name, "skipped": omit, "files": files}
        if creating:
            new = (marker, record)
            break
        if record != prior:
            raise ValueError(f"stale legacy stage {name}: check sources, config, parents or outputs")
        tip = digest(marker)
        count += 1
    if current is not None:
        own = owned(current, cfg)
        inventory = {path for path in inventory if not belongs(path, own)}
    if inventory:
        raise ValueError(f"unverified or partial legacy output {min(inventory)}; it belongs to no resumable stage")
    if stage is None:
        return f"{count} {tip} {optional}"
    if new is None:
        raise ValueError(f"out-of-order legacy stage {stage}")
    marker, record = new
    markers.mkdir(parents=True, exist_ok=True)
    tmp = marker.with_suffix(".tmp")
    with tmp.open("w") as stream:
        json.dump(record, stream, sort_keys=True)
    tmp.replace(marker)
    return digest(marker)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--stage")
    parser.add_argument("--parent")
    parser.add_argument("--skipped", action="store_true")
    print(verify(**vars(parser.parse_args())))

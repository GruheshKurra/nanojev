"""One requested stage per invocation. Planning is read-only and imports no ML libraries."""

import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from mini.budget import Budget, core_projection
from mini.protocol import (
    PARENT,
    RESULTS,
    STAGES,
    arms,
    digest,
    forecast,
    identity,
    outputs,
    plan,
    require,
    revision,
    selected_arms,
    validate,
    verify,
    verify_chain,
)
from mini.supervisor import MIN_WORK_S, PROVIDER_LAG_S, event, locked, publish, settle, supervise
from mini.supervisor import read as read_json
from nanojev.config import load_config


def execution_flags(p):
    p.add_argument("--execute", action="store_true", help="approved pod only, defaults to planning")
    p.add_argument("--approved-usd", type=float)
    p.add_argument("--spent", type=float, help="actual cumulative bill so far, including storage")
    p.add_argument("--rate", type=float, help="hourly USD, at least the pod's billed rate")
    p.add_argument("--storage", type=float, help="remaining storage and other fees in USD")
    p.add_argument("--overhead-s", type=float)
    p.add_argument("--positions-s", type=float, default=0.0)
    p.add_argument("--update-s", type=float, default=0.0)
    p.add_argument(
        "--evaluation-s",
        type=float,
        default=0.0,
        help="total evaluation and calibration allowance, excluding specialist validation for core/replication",
    )
    p.add_argument(
        "--reviewed-overrun",
        nargs=2,
        metavar=("ATTEMPT", "NOTE"),
        help="only after review and fresh spending approval, with a note for the ledger",
    )
    p.add_argument("--stop-at", type=int, help="optional earlier UTC Unix stop deadline")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--config", default="configs/mini.yaml")
    execution_flags(p)
    p.add_argument("--audit", help="approved prepare manifest SHA256 after manual review")
    p.add_argument("--open-final", action="store_true", help="permit locked final scoring")
    p.add_argument(
        "--close-partial",
        action="store_true",
        help="permanently close an interrupted core or replication stage and score all completed arms",
    )
    return p


def budget(args, cfg):
    job = (
        plan(args.stage, cfg)
        if args.stage != "demo"
        else {
            "stage": "demo",
            "mlm_positions": 0,
            "discarded_mlm_positions": 0,
            "decision_updates": 0,
            "diagnostic_updates": 0,
            "cumulative_limit_usd": 20,
        }
    )
    if args.stage != "demo" and args.close_partial:
        require(args.stage in ("core", "replication"), "only core and replication have partial closeout")
        job.update(mlm_positions=0, decision_updates=0, arms="completed prefix")
    required = (args.spent, args.rate, args.storage, args.overhead_s)
    if any(v is None for v in required):
        require(
            not args.execute and all(v is None for v in required), "need spent, rate, storage and overhead"
        )
        return {**job, "forecast": "unknown until prices and timings supplied"}
    quote = forecast(
        job,
        args.rate,
        args.spent,
        args.storage,
        args.overhead_s,
        args.positions_s,
        args.update_s,
        args.evaluation_s,
    )
    if args.stage in ("core", "replication"):
        quote["scope"] = (
            "Preliminary. Execution adds measured validation and enforces the pilot evaluation estimate."
        )
    return {**job, **quote}


def environment():
    from importlib.metadata import version

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    torch.use_deterministic_algorithms(True)

    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "need one GPU")
    return {
        "device": torch.cuda.get_device_name(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "cuda": torch.version.cuda,
        "capability": list(torch.cuda.get_device_capability()),
        "bf16": torch.cuda.is_bf16_supported(),
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip(),
        "python": sys.version,
        "dependencies": {
            name: version(name)
            for name in (
                "torch",
                "pyyaml",
                "tqdm",
                "transformers",
                "datasets",
                "numpy",
                "scikit-learn",
                "scipy",
                "tokenizers",
                "matplotlib",
            )
        },
    }


def work(path, cfg, check, selected=None):
    from mini import baselines, evaluate, train
    from mini.benchmark import questions
    from mini.data import prepare, tokenizer
    from mini.report import report
    from nanojev.utils import read_jsonl, write_json

    stage = path.name
    if stage == "prepare":
        start = time.monotonic()
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--junitxml", str(path / "tests.xml")], check=True
        )
        tested = time.monotonic()
        check()
        prepare(path, cfg, check)
        write_json(
            path / "timing.json", {"tests_s": tested - start, "preparation_s": time.monotonic() - tested}
        )
        return
    data = path.parent / "prepare"
    qtok = tokenizer(cfg)
    if stage == "feasibility":
        start = time.monotonic()
        baselines.fit(path, data)
        dev = questions(read_jsonl(data / "rules-dev.jsonl"))
        write_json(
            path / "development.json",
            {
                "controls": baselines.controls(path, dev),
                "rule_only": baselines.refund_fixture(),
                "baseline_s": time.monotonic() - start,
            },
        )
        check()
        timing = train.pretrain(path, cfg, qtok, 1234, 200, check)
        pilot = train.decision(path, cfg, qtok, "initial", 1234, check, pilot=True)
        control = train.decision(path, cfg, qtok, "ettin", cfg["seeds"][0], check)
        before = time.monotonic()
        evaluate.development(path, cfg, qtok, check)
        measurements = dict(
            **timing, **pilot, discarded_decision_steps=20, development_and_report_s=time.monotonic() - before
        )
        # The full control run measures updates and validation better than the 20-step pilot.
        measurements["update_s"] = max(pilot["update_s"], control["update_s"])
        measurements["validation_s"] = max(pilot["validation_s"], control["validation_s"])
        write_json(path / "timing.json", measurements)
        projection = core_projection(cfg, measurements, check.args, check.costs())
        write_json(path / "core-forecast.json", projection)
        print(
            f"Provisional core total USD {projection['cumulative_usd']:.3f}. Stop for review and billing.",
            flush=True,
        )
        return
    if stage != "core":
        for previous in ["core"] + ([] if stage == "replication" else ["replication"]):
            vals = [
                r["validation"] for r in read_json(path.parent / previous / "mlm.json") if "validation" in r
            ]
            require(vals[-1] < vals[0], "validation has not fallen. Stop and investigate before extending")
    if stage == "diagnostics":
        before = time.monotonic()
        evaluate.diagnostics(path, cfg, qtok, check)
        write_json(path / "timing.json", {"diagnostics_s": time.monotonic() - before})
        publish(path / "cost.json", check.costs())
        report(path, cfg)
        return
    if stage == "core":
        floor = read_json(path.parent / "feasibility" / "floor.json")
        require(
            floor["above"],
            "Ettin is not above chance on development rules. Amend the protocol before core",
        )
    if selected is None and stage in ("core", "replication"):
        write_json(
            path / "mlm-timing.json",
            train.pretrain(path, cfg, qtok, 1234 if stage == "core" else 5678, 3052, check),
        )
    if stage == "rlcd":
        write_json(path / "gradient-check.json", train.gradient_check())
    for label, seed in selected or arms(stage, cfg):
        check()
        train.decision(path, cfg, qtok, label, seed, check)
    check()
    before = time.monotonic()
    evaluate.final(path, cfg, qtok, check, selected=selected)
    write_json(path / "timing.json", {"evaluation_and_analysis_s": time.monotonic() - before})
    publish(path / "cost.json", check.costs())
    report(path, cfg, selected=selected)


def execute(args, cfg, job):
    study = identity(cfg)
    root = RESULTS / digest(study)
    with guarded(args, root, job) as (common, started, limit):
        launch(root, study, args, started, limit, common)


@contextmanager
def guarded(args, root, job, pod=None):
    """Hold a global lease, reconcile the last attempt and bind all paid work to a provider deadline."""

    require(
        sys.platform == "linux" and os.getenv("RUNPOD_POD_ID") and os.getenv("TMUX"),
        "requires RunPod in named tmux",
    )
    require(
        args.approved_usd
        and math.isfinite(args.approved_usd)
        and 0 < args.approved_usd <= job["cumulative_limit_usd"],
        "enter actual authorised cumulative amount within stage ceiling",
    )
    require(args.stage == "prepare" or args.evaluation_s > 0, "include evaluation timing")
    if args.stage not in ("prepare", "feasibility", "demo"):
        require(args.open_final, "final evaluation requires --open-final")
    started = time.monotonic()
    require(
        root.parent == RESULTS
        and RESULTS.resolve() == RESULTS
        and not RESULTS.is_relative_to(Path.cwd().resolve())
        and not root.is_symlink(),
        "use the shared results volume outside the checkout",
    )
    print(f"Study directory {root}", flush=True)
    if args.stage == "demo":
        require(
            re.fullmatch("[0-9a-f]{64}", root.name) and root.is_dir() and root.resolve() == root,
            "use an existing study directory",
        )
    else:
        root.mkdir(parents=True, exist_ok=True)
    with locked(RESULTS):
        prior = settle(root, args.spent, args.storage, args.reviewed_overrun)
        if args.stage in ("prepare", "feasibility", "core"):
            require(prior["active_hours"] < 30, "active time budget reached")
        args.spent = max(args.spent, prior["spent"])
        # The 20% contingency covers both GPU time and fees.
        allowance = (args.approved_usd - args.spent - 1.2 * args.storage) * 3600 / (1.2 * args.rate)
        remaining_s = allowance - (time.monotonic() - started) - PROVIDER_LAG_S
        require(
            math.isfinite(remaining_s) and remaining_s > MIN_WORK_S + 300 and args.overhead_s >= 120,
            "insufficient budget for work, review and shutdown",
        )
        now = time.time()
        deadline = int(now + remaining_s)
        if args.stop_at is not None:
            deadline = min(deadline, args.stop_at)
        require(deadline - now > 300, "stop deadline too soon")
        with supervise(root, args, deadline, pod) as common:
            limit = time.monotonic() - started + common["stop_at"] - time.time() - 60
            with timed(root, args, job, common, started, limit):
                yield common, started, limit


def runtime(path, parents):
    env = environment()
    for name in parents:
        require(
            read_json(path.parent / name / "runtime.json") == env, "environment differs from parent stage"
        )
    config = path / "runtime.json"
    if config.exists():
        require(read_json(config) == env, "environment changed on resume")
    else:
        publish(config, env)


@contextmanager
def timed(root, args, job, common, started, limit):
    path = root / args.stage

    def timeout(signum, frame):
        if signum == signal.SIGTERM:
            raise InterruptedError("operator stop")
        raise TimeoutError("budget stop. Verify independent shutdown")

    event(
        root,
        **common,
        status="started",
        full_stage=job,
        arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    )
    previous = {sig: signal.signal(sig, timeout) for sig in (signal.SIGALRM, signal.SIGTERM)}
    finished = False
    try:
        remaining = limit - (time.monotonic() - started)
        require(remaining > 0, "stop deadline reached")
        signal.setitimer(signal.ITIMER_REAL, remaining)
        if args.stage == "demo":
            require(
                job["cumulative_usd"] <= args.approved_usd and job["seconds"] - 120 <= remaining,
                "demo exceeds approval",
            )
        yield
        finished = True
    except BaseException as exc:
        event(
            root,
            **common,
            status="failed",
            reason=type(exc).__name__,
            partial={
                "trained": [arm.parent.name for arm in path.glob("*/trained.json")],
                "scored": [arm.parent.name for arm in path.glob("*/metrics.json")],
            },
        )
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        elapsed = time.monotonic() - started
        event(
            root,
            **common,
            status="finished" if finished else "interrupted",
            elapsed_s=elapsed,
            estimated_gpu_usd=elapsed * args.rate / 3600,
        )


def launch(root, study, args, started, limit, common):
    path = root / args.stage
    cfg = study["config"]
    parents = verify_chain(root, PARENT[args.stage], study) if args.stage in PARENT else {}
    if parents:
        require(args.audit == parents["prepare"], "manual data and wording audit missing or stale")
    if "feasibility" in parents:
        replay = read_json(root / "feasibility" / "replay.json")
        require(
            replay["step"] == 200
            and all(replay[k] is True for k in ("exact_weights", "exact_optimizer", "exact_rng")),
            "failed replay",
        )
    record = {"study": study, "stage": args.stage, "parents": parents}
    require(not path.is_symlink(), "unexpected stage link")
    path.mkdir(exist_ok=True)
    require(not any(p.is_symlink() for p in path.rglob("*")), "symlink in stage")
    selected = selected_arms(path, cfg, args.close_partial)
    if (path / "complete.json").exists():
        print("verified", verify(path, record))
        return
    if (path / "inputs.json").exists():
        require(read_json(path / "inputs.json") == record, "study mismatch")
    else:
        require(not any(path.iterdir()), "unexpected artefacts in new stage")
        publish(path / "inputs.json", record)
    check = Budget(path, cfg, args, common, started, limit)
    event(root, **common, status="checkout", revision=revision())
    runtime(path, parents)
    check()
    if selected and not (path / "partial.json").exists():
        publish(path / "partial.json", selected)
    work(path, cfg, check, selected)
    check()
    require(identity(cfg) == study, "code changed during execution")
    if parents:
        require(verify_chain(root, PARENT[args.stage], study) == parents, "parent changed during execution")
    if args.stage in ("prepare", "feasibility"):
        publish(path / "cost.json", check.costs())
    manifest = outputs(path)
    check()
    publish(path / "complete.json", {"inputs": record, "outputs": manifest})
    print("verified", verify(path, record))


def main():
    args = parser().parse_args()
    cfg = load_config(args.config)
    validate(cfg)
    job = budget(args, cfg)
    print(json.dumps(job, indent=2))
    if args.execute:
        execute(args, cfg, job)


if __name__ == "__main__":
    main()

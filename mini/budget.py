"""Charge measured elapsed time plus a conservative forecast at every durable checkpoint."""

import math
import time
from pathlib import Path

from mini.protocol import EPOCH, FORK, RUN, checksum, forecast, plan, require
from mini.supervisor import event, lines, publish, read

# Forecasts use the slowest of the most recent windows, so one slow window cannot block every retry.
RECENT = 3


def remaining(path, cfg, partial=False, progress=None):
    """Credit only progress bound to the exact latest file. Training additionally verifies embedded identity."""

    def credit(folder, first, last):
        done = cursor(folder, first, last)
        if progress is not None:
            progress[folder] = done
        return done

    stage = path.name
    job = plan(stage, cfg)
    if partial:
        return {**job, "mlm_positions": 0, "decision_updates": 0}
    if job["mlm_positions"]:
        done = credit(path, 200 if stage == "core" else 0, 200 if stage == "feasibility" else 3052)
        job["mlm_positions"] -= done * 8192
    if stage == "feasibility":
        job["diagnostic_updates"] -= credit(path / "initial-1234", 0, 20)
    for label, seed in job["arms"]:
        if reused(path, label, seed):
            job["decision_updates"] -= RUN
            continue
        job["decision_updates"] -= credit(path / f"{label}-{seed}", FORK if stage == "rlcd" else 0, RUN)
    return job


def reused(path, label, seed):
    """Core copies the completed feasibility control instead of training it again."""
    earlier = path.parent / "feasibility" / f"{label}-{seed}"
    return (
        path.name == "core"
        and label == "ettin"
        and (earlier / "trained.json").exists()
        and not (path / f"{label}-{seed}" / "latest.pt").exists()
    )


def pending(path, temp, step):
    """Journal the next digest before atomically exchanging latest.pt."""
    publish(path.parent / "pending.json", {"sha256": checksum(temp), "step": step})


def cursor(path, first, last):
    latest = path / "latest.pt"
    record = path / "cursor.json"
    if not latest.exists():
        require(not record.exists(), "missing checkpoint")
        return 0
    digest = checksum(latest)
    journal = path / "pending.json"
    info = read(record) if record.exists() else {}
    if info.get("sha256") != digest and journal.exists():
        # Crash between renaming the checkpoint and publishing its committed cursor.
        info = read(journal)
        require(info["sha256"] == digest and first <= info["step"] <= last, "invalid checkpoint cursor")
        publish(record, info)
    require(info.get("sha256") == digest and first <= info["step"] <= last, "invalid checkpoint cursor")
    return info["step"] - first


def evaluation_estimate(timing, runs):
    """Scale development to 400 vs 80 groups. Use one validation pass per calibration as a proxy."""
    return runs * (5 * timing["development_and_report_s"] + timing["validation_s"])


def core_projection(cfg, timing, args, costs):
    """Planning scenario only. A new approval and reconciled invoice are always required."""
    job = plan("core", cfg)
    # The feasibility control is reused, so core trains one arm fewer.
    job["decision_updates"] -= RUN
    runs = len(job["arms"])
    validation = 3 * runs * timing["validation_s"]
    evaluation = evaluation_estimate(timing, runs)
    spent = args.spent + costs["estimated_gpu_usd"]
    # Reserve a separate shutdown for the current pilot before any future core rental.
    projection = forecast(
        job,
        args.rate,
        spent,
        args.storage,
        args.overhead_s + 120,
        timing["positions_s"],
        timing["update_s"],
        validation + evaluation,
    )
    return {
        **projection,
        "stage": "core",
        "status": "stop for review"
        if projection["cumulative_usd"] <= job["cumulative_limit_usd"]
        else "over proposed ceiling",
        "proposed_ceiling_usd": job["cumulative_limit_usd"],
        "mlm_positions": job["mlm_positions"],
        "decision_updates": job["decision_updates"],
        "validation_s": validation,
        "evaluation_s": evaluation,
        "assumptions": {
            "spent_before_remaining_fees_usd": spent,
            "hourly_usd": args.rate,
            "remaining_fees_usd": args.storage,
            "core_overhead_s": args.overhead_s,
            "feasibility_shutdown_s": 120,
            "contingency": 0.20,
            "evaluation": "Five development suites and one calibration proxy per specialist, plus three validations.",
            "review": "Reconcile the pilot. Replace carried-forward overhead, fees and prices. Include MLM validation, I/O, calibration, analysis and retries. No launch authorised.",
        },
    }


class Budget:
    def __init__(self, path, cfg, args, common, started, limit):
        self.path = path
        self.args = args
        self.common = common
        self.started = started
        self.limit = limit
        self.progress = {}
        self.job = remaining(path, cfg, args.close_partial, self.progress)
        self.validation_s = 0.0
        self.evaluation_s = args.evaluation_s
        self.windows = {True: [], False: []}
        # A retry cannot reset observed slowdowns by resubmitting optimistic CLI timings.
        for sample in lines(path.parent / "ledger.jsonl"):
            if sample.get("stage") == path.name and sample.get("observed"):
                self.observe(**sample["observed"])
        mlm_s = [8192 / args.positions_s] if args.positions_s else []
        update_s = [args.update_s] if args.update_s else []
        if path.name in ("core", "replication"):
            pilot = read(path.parent / "feasibility" / "timing.json")
            mlm_s.append(8192 / pilot["positions_s"])
            update_s.append(pilot["update_s"])
            self.validation_s = pilot["validation_s"]
            if not args.close_partial:
                self.evaluation_s = max(self.evaluation_s, evaluation_estimate(pilot, len(self.job["arms"])))
        self.floor = {True: max(mlm_s, default=0.0), False: max(update_s, default=0.0)}
        self.reforecast("launch")

    @property
    def rate(self):
        slowest = max(self.windows[True][-RECENT:] or [self.floor[True]])
        return 8192 / slowest if slowest else 0.0

    @property
    def update_s(self):
        return max(self.windows[False][-RECENT:] or [self.floor[False]])

    def observe(self, mlm, seconds):
        require(math.isfinite(seconds) and seconds > 0, "invalid measured duration")
        self.windows[bool(mlm)].append(seconds)

    def __call__(self, *alarm):
        if alarm or time.monotonic() - self.started >= self.limit:
            raise TimeoutError("budget stop. Verify independent shutdown")

    def costs(self):
        elapsed = time.monotonic() - self.started
        gpu = elapsed * self.args.rate / 3600
        return {
            "elapsed_s": elapsed,
            "estimated_gpu_usd": gpu,
            "cumulative_estimate_usd": self.args.spent + gpu + self.args.storage,
        }

    def checkpoint(self, latest, step, history):
        latest = Path(latest)
        folder = latest.parent
        mlm = folder == self.path
        first = (200 if self.path.name == "core" else 0) if mlm else (FORK if self.path.name == "rlcd" else 0)
        previous = first + self.progress[folder]
        require(step > previous and history[-1]["step"] == step, "stale checkpoint")
        next_cursor = read(folder / "pending.json")
        require(next_cursor["step"] == step, "inconsistent checkpoint cursor")
        window = [r["seconds"] for r in history if previous < r["step"] <= step]
        require(
            len(window) == step - previous and all(math.isfinite(v) and v > 0 for v in window),
            "invalid step durations",
        )
        publish(folder / "cursor.json", next_cursor)
        self.progress[folder] = step - first
        if mlm:
            self.job["mlm_positions"] -= 8192 * len(window)
        else:
            field = "diagnostic_updates" if self.path.name == "feasibility" else "decision_updates"
            self.job[field] -= len(window)
        observed = {"mlm": mlm, "seconds": sum(window) / len(window)}
        self.observe(**observed)
        self.reforecast(f"{folder.name}/{step}", observed)

    def reforecast(self, point, observed=None):
        self()
        args = self.args
        costs = self.costs()
        # Final suites and calibration remain reserved in addition to remaining validation.
        validation_passes = (
            sum(3 - self.progress[self.path / f"{label}-{seed}"] // EPOCH for label, seed in self.job["arms"])
            if self.validation_s and not args.close_partial
            else 0
        )
        evaluation_s = self.evaluation_s + validation_passes * self.validation_s
        prediction = forecast(
            self.job,
            args.rate,
            args.spent + costs["estimated_gpu_usd"],
            args.storage,
            args.overhead_s,
            self.rate,
            self.update_s,
            evaluation_s,
        )
        event(
            self.path.parent,
            **self.common,
            status="forecast",
            checkpoint=point,
            remaining=self.job,
            observed=observed,
            rates={"positions_s": self.rate, "update_s": self.update_s, "evaluation_s": evaluation_s},
            forecast=prediction,
            **costs,
        )
        print(f"{point} projected cumulative cost USD {prediction['cumulative_usd']:.3f}", flush=True)
        require(prediction["cumulative_usd"] <= args.approved_usd, "remaining work exceeds approval")
        require(
            prediction["seconds"] - 120 <= self.limit - costs["elapsed_s"],
            "remaining work exceeds stop deadline",
        )

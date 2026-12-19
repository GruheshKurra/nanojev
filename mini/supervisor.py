"""RunPod spending guard. The provider's stopAt is the hard deadline.

The operator sets stopAt with an account key when creating or starting the pod. A pod's own
RUNPOD_API_KEY can read the pod and stop it, but RunPod refuses it a stopAt change (tested 19 December
2026). Before any work the worker reads stopAt and refuses unless it falls within the budget. When work
ends, or fails, the worker stops its own pod. Each launch is one attempt in RESULTS/ledger.jsonl. The next
launch reconciles it against the operator's actual bill, never below the ledger's worst-case charge.

The pod-scoped key is read from the environment and never written anywhere.
"""

import json
import math
import os
import time
import urllib.request
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime

from mini.protocol import RESULTS, require

API = "https://api.runpod.io/v2"
# RunPod stops a pod within about 90 seconds of stopAt.
PROVIDER_LAG_S = 90
# Least useful work time before the provider stop.
MIN_WORK_S = 300


def read(path):
    return json.loads(path.read_text())


def publish(path, record):
    temp = path.with_suffix(".json.tmp")
    require(not temp.is_symlink() and not path.is_symlink(), "unsafe publication path")
    with temp.open("w") as stream:
        stream.write(json.dumps(record, allow_nan=False))
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def event(root, **fields):
    record = {"time": time.time(), "study": root.name, **fields}
    line = json.dumps(record, allow_nan=False) + "\n"
    for directory in (root.parent, root):
        require(not (directory / "ledger.jsonl").is_symlink(), "linked ledger")
        with (directory / "ledger.jsonl").open("a") as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())


def lines(path):
    """Ledger records. Only a torn final line, from a crash during a write, is skipped."""
    if not path.exists():
        return []
    rows = path.read_text().splitlines()
    records = []
    for i, row in enumerate(rows):
        try:
            records.append(json.loads(row))
        except json.JSONDecodeError:
            require(i == len(rows) - 1, "corrupt ledger line")
    return records


@contextmanager
def locked(base):
    """Single owner across revisions."""
    import fcntl

    lock = base / "running.lock"
    require(base.resolve() == base and not lock.is_symlink(), "linked volume or lock")
    with lock.open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def stamp(when):
    return datetime.fromtimestamp(when, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse(value):
    return None if not value else int(datetime.fromisoformat(value).timestamp())


class Pod:
    def __init__(self, pod_id, key, opener=urllib.request.urlopen):
        require(pod_id and key, "needs RUNPOD_POD_ID and the pod's RUNPOD_API_KEY")
        self.id = pod_id
        self.key = key
        self.opener = opener

    def call(self, method, suffix="", body=None):
        request = urllib.request.Request(
            f"{API}/pods/{self.id}{suffix}",
            method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
        )
        with self.opener(request, timeout=20) as response:
            text = response.read()
        return json.loads(text) if text else {}

    def info(self):
        info = self.call("GET")
        require(info.get("id") == self.id, "provider returned another pod")
        rate = info.get("cost")
        require(
            type(rate) in (int, float) and math.isfinite(rate) and rate > 0 and not info.get("locked"),
            "pod must be unlocked with a known hourly cost",
        )
        return {
            "stop_at": parse(info.get("stopAt")),
            "rate": float(rate),
            "started": parse(info.get("startedAt")),
        }

    def stop(self):
        self.call("POST", "/action", {"action": "stop"})


def arm(pod, deadline):
    """Confirm from a fresh read that the provider stops the pod within the budget."""
    info = pod.info()
    stop = info["stop_at"]
    require(
        stop is not None and stop <= deadline,
        f"set the pod's stopAt no later than {stamp(deadline)} with your account key, then relaunch",
    )
    require(stop - time.time() > MIN_WORK_S, "provider stop time too soon for any work")
    return info


# Time allowed for the stop call itself before the provider stops billing.
STOP_S = 60


def release(pod, hard, record):
    """Record the stop before making it, since the container may die mid-call. Correct it on failure."""
    record(min(hard, int(time.time()) + STOP_S))
    try:
        pod.stop()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Could not stop the pod ({type(exc).__name__}). It stops at {stamp(hard)}.", flush=True)
        record(hard)


def charge(attempt):
    """Worst-case cumulative USD after one attempt: the declared prior plus every second the pod could bill."""
    if "stop_at" not in attempt:
        return attempt["prior_usd"]
    seconds = attempt["stop_at"] - attempt["billed_from"] + PROVIDER_LAG_S
    return attempt["prior_usd"] + max(seconds, 0) * attempt["rate"] / 3600


def attempts(records):
    """Fold the ledger into one entry per attempt, in launch order."""
    found = {}
    for r in records:
        a = r.get("attempt")
        if r.get("status") == "requested":
            require(a not in found, "duplicate attempt")
            found[a] = dict(r["request"])
        elif a in found and r.get("status") in ("armed", "released") and "stop_at" in r:
            found[a]["stop_at"] = r["stop_at"]
        elif a in found and r.get("status") == "reconciled":
            found[a]["spent"] = r["spent"]
            found[a]["storage_usd"] = r["storage_usd"]
        elif a in found and r.get("status") == "reviewed":
            found[a]["reviewed"] = r["note"]
    return list(found.values())


def reconciled(base):
    """Cumulative spend floor, active hours and any unreviewed overrun, from the shared ledger alone."""
    ledger = base / "ledger.jsonl"
    require(not ledger.is_symlink(), "linked ledger")
    require(ledger.exists() or not any(base.glob("*/prepare/inputs.json")), "missing shared ledger")
    found = attempts(lines(ledger))
    spent = 0.0
    overrun = None
    seconds = 0.0
    for a in found:
        floor = charge(a)
        actual = a.get("spent")
        if actual is not None:
            require(actual >= floor - 1e-9, "reconciled bill is below the worst-case ledger charge")
        spent = max(spent, floor if actual is None else actual)
        if "stop_at" in a:
            seconds += max(a["stop_at"] - a["billed_from"], 0) + PROVIDER_LAG_S
        if spent > a["approved_usd"] + 1e-9 and "reviewed" not in a:
            overrun = a["attempt"]
    summary = {"spent": spent, "active_hours": seconds / 3600}
    pending = [a["attempt"] for a in found if "stop_at" in a and "spent" not in a]
    if pending:
        summary["unreconciled"] = pending
    if overrun:
        summary["overrun_attempt"] = overrun
    return summary


def settle(root, spent, storage, review=None):
    """Record the cumulative bill for attempts awaiting it, never below their worst-case ledger charge."""
    base = root.parent
    for a in attempts(lines(base / "ledger.jsonl")):
        if "stop_at" in a and "spent" not in a:
            total = max(spent, charge(a))
            if total > spent:
                print(f"Using the ledger's worst-case charge USD {total:.4f} for {a['attempt']}.", flush=True)
            event(root, attempt=a["attempt"], status="reconciled", spent=total, storage_usd=storage)
    summary = reconciled(base)
    if summary.get("overrun_attempt"):
        require(
            review and review[0] == summary["overrun_attempt"] and review[1].strip(),
            "review the last overrun and record a note with fresh approval before continuing",
        )
        event(root, attempt=review[0], status="reviewed", note=review[1].strip())
        summary = reconciled(base)
    return summary


@contextmanager
def supervise(root, args, deadline, pod=None):
    pod = pod or Pod(os.environ.get("RUNPOD_POD_ID"), os.environ.get("RUNPOD_API_KEY"))
    attempt = uuid.uuid4().hex
    first = pod.info()
    require(first["rate"] <= args.rate, f"the pod bills USD {first['rate']}/h, above --rate")
    base = root.parent
    earlier = [a for a in attempts(lines(base / "ledger.jsonl")) if "stop_at" in a]
    billed_from = max([first["started"] or int(time.time())] + [a["stop_at"] for a in earlier])
    request = {
        "attempt": attempt,
        "pod": pod.id,
        "stage": args.stage,
        "deadline": deadline,
        "approved_usd": args.approved_usd,
        "prior_usd": args.spent,
        "rate": args.rate,
        "billed_from": billed_from,
    }
    common = {"attempt": attempt, "stage": args.stage, "spent": args.spent}
    event(root, **common, status="requested", request=request)
    info = arm(pod, deadline)
    event(root, **common, status="armed", stop_at=info["stop_at"])
    try:
        yield dict(common, stop_at=info["stop_at"])
    finally:
        print("Stopping the pod. Reconcile the bill at the next launch.", flush=True)
        release(pod, info["stop_at"], lambda when: event(root, **common, status="released", stop_at=when))


if __name__ == "__main__":
    print(json.dumps(reconciled(RESULTS)))

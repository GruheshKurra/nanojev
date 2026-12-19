"""Synthetic operational checks for the approved pod test job. Never contact a provider."""

import io
import json
import time
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from mini import run, supervisor
from mini.budget import Budget, core_projection, pending, remaining
from mini.protocol import checksum, digest, outputs, selected_arms, verify_chain
from mini.supervisor import Pod, publish, read, reconciled, settle, supervise

CFG = {"seeds": [1234, 2345, 3456]}


def options(**changes):
    settings = {
        "stage": "feasibility",
        "approved_usd": 5,
        "spent": 1,
        "overhead_s": 120,
        "rate": 1,
        "storage": 0,
        "positions_s": 10000,
        "update_s": 0.1,
        "evaluation_s": 10,
        "close_partial": False,
        "reviewed_overrun": None,
        "stop_at": None,
        "open_final": False,
    }
    return SimpleNamespace(**(settings | changes))


class FakeRunpod:
    """Stands in for RunPod REST v2 as a pod's own key sees it: read and stop, never edit."""

    def __init__(self, rate=1.0, stop_in=590, locked=False, fail_stop=False, on_stop=None):
        self.pod = {
            "id": "synthetic",
            "cost": rate,
            "locked": locked,
            "startedAt": stamp(time.time() - 60),
            "stopAt": None if stop_in is None else stamp(time.time() + stop_in),
            "status": "RUNNING",
        }
        self.fail_stop = fail_stop
        self.on_stop = on_stop
        self.calls = []

    def __call__(self, request, timeout):
        body = json.loads(request.data) if request.data else None
        self.calls.append((request.get_method(), request.full_url, body))
        assert request.headers["Authorization"] == "Bearer pod-key"
        assert request.get_method() != "PATCH", "a pod key cannot change stopAt"
        if request.full_url.endswith("/action"):
            assert body == {"action": "stop"}
            if self.on_stop:
                self.on_stop()
            if self.fail_stop:
                raise OSError("network down")
            self.pod.update(status="EXITED", stopAt=None)
        return io.BytesIO(json.dumps(self.pod).encode())

    @property
    def stopped(self):
        return self.pod["status"] == "EXITED"

    def client(self):
        return Pod("synthetic", "pod-key", self)


def stamp(when):
    return datetime.fromtimestamp(when, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def unix(value):
    return int(datetime.fromisoformat(value).timestamp())


def test_guard_checks_provider_deadline_and_stops_pod_on_failure(tmp_path):
    api = FakeRunpod()
    stop = unix(api.pod["stopAt"])
    study = tmp_path / "study"
    study.mkdir()
    with pytest.raises(RuntimeError), supervise(study, options(), stop + 60, api.client()) as common:
        assert common["stop_at"] == stop
        raise RuntimeError
    assert api.stopped
    statuses = [r["status"] for r in supervisor.lines(tmp_path / "ledger.jsonl")]
    assert statuses == ["requested", "armed", "released"]
    assert "pod-key" not in (tmp_path / "ledger.jsonl").read_text()


@pytest.mark.parametrize(
    "api,match",
    [
        (FakeRunpod(stop_in=None), "set the pod's stopAt"),
        (FakeRunpod(stop_in=7200), "set the pod's stopAt"),
        (FakeRunpod(stop_in=100), "too soon"),
        (FakeRunpod(rate=2.0), "above --rate"),
        (FakeRunpod(locked=True), "unlocked"),
    ],
)
def test_guard_refuses_before_any_work(tmp_path, api, match):
    study = tmp_path / "study"
    study.mkdir()
    with (
        pytest.raises(ValueError, match=match),
        supervise(study, options(), int(time.time()) + 3600, api.client()),
    ):
        pytest.fail("work started without a confirmed provider deadline")
    assert not api.stopped


def test_stop_is_recorded_before_the_container_can_die(tmp_path):
    seen = []
    api = FakeRunpod(on_stop=lambda: seen.append(supervisor.lines(tmp_path / "ledger.jsonl")[-1]))
    study = tmp_path / "study"
    study.mkdir()
    with supervise(study, options(), int(time.time()) + 3600, api.client()) as common:
        pass
    assert seen[0]["status"] == "released" and seen[0]["stop_at"] < common["stop_at"]


def test_core_reuses_feasibility_control_and_resumes(tmp_path):
    from mini import train

    identity = {"label": "ettin", "seed": 1234, "pilot": False}
    earlier = tmp_path / "feasibility" / "ettin-1234"
    earlier.mkdir(parents=True)
    for name in ("latest.pt", "final.pt", "history.json"):
        (earlier / name).write_text(name)
    (earlier / "full-groups.json").write_text("development scores")
    publish(
        earlier / "trained.json",
        {
            "identity": identity,
            "hashes": {n: checksum(earlier / n) for n in ("latest.pt", "final.pt", "history.json")},
        },
    )
    core = tmp_path / "core"
    out = core / "ettin-1234"
    out.mkdir(parents=True)
    before = remaining(core, CFG)["decision_updates"]
    train.reuse(out, identity)
    assert not (out / "full-groups.json").exists()
    train.verify_arm(out, identity)
    # A later launch credits the copied arm in full through its cursor.
    assert remaining(core, CFG)["decision_updates"] == before
    other = tmp_path / "core-retry" / "ettin-1234"
    other.mkdir(parents=True)
    with pytest.raises(ValueError, match="invalid completed arm"):
        train.reuse(other, dict(identity, seed=1))


def test_failed_stop_falls_back_to_provider_deadline(tmp_path):
    api = FakeRunpod(fail_stop=True)
    study = tmp_path / "study"
    study.mkdir()
    with supervise(study, options(), int(time.time()) + 3600, api.client()) as common:
        pass
    released = supervisor.lines(tmp_path / "ledger.jsonl")[-1]
    assert not api.stopped and released["stop_at"] == common["stop_at"]


def test_ledger_bill_floor_and_overrun_review(tmp_path):
    api = FakeRunpod(rate=3600.0)
    study = tmp_path / "study"
    study.mkdir()
    args = options(rate=3600.0, approved_usd=5000, spent=1)
    with supervise(study, args, int(time.time()) + 600, api.client()):
        pass
    summary = reconciled(tmp_path)
    # Billed from pod start to its own stop, plus the stop call and provider lag.
    assert summary["unreconciled"] and 1 + 210 <= summary["spent"] < 1 + 220
    # A low bill is raised to the worst case the ledger can prove.
    assert settle(study, 1, 0.25)["spent"] == pytest.approx(summary["spent"])
    assert "unreconciled" not in reconciled(tmp_path)
    args = options(rate=3600.0, approved_usd=2, spent=reconciled(tmp_path)["spent"])
    api = FakeRunpod(rate=3600.0)
    with supervise(study, args, int(time.time()) + 600, api.client()) as common:
        attempt = common["attempt"]
    with pytest.raises(ValueError, match="review the last overrun"):
        settle(study, 0, 0)
    with pytest.raises(ValueError, match="review the last overrun"):
        settle(study, 0, 0, (attempt, "  "))
    assert "overrun_attempt" not in settle(study, 0, 0, (attempt, "reviewed bill, fresh approval"))


def test_torn_last_ledger_line_is_skipped_but_not_a_middle_one(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text('{"status": "x"}\n{"stat')
    assert supervisor.lines(ledger) == [{"status": "x"}]
    ledger.write_text('{"stat\n{"status": "x"}\n')
    with pytest.raises(ValueError, match="corrupt"):
        supervisor.lines(ledger)


def test_forecast_charges_slow_updates_and_credits_only_saved_steps(tmp_path):
    path = tmp_path / "study" / "feasibility"
    path.mkdir(parents=True)
    check = Budget(path, CFG, options(), {"stage": "feasibility"}, time.monotonic(), 1000)
    latest = path / "latest.pt"
    latest.write_bytes(b"state")
    pending(latest, latest, 1)
    with pytest.raises(ValueError, match="exceeds approval"):
        check.checkpoint(latest, 1, [{"step": 1, "seconds": 120}])
    assert remaining(path, CFG)["mlm_positions"] == 199 * 8192
    assert read(path / "cursor.json")["sha256"] == checksum(latest)
    with pytest.raises(ValueError, match="exceeds approval"):
        Budget(path, CFG, options(), {"stage": "feasibility"}, time.monotonic(), 1000)
    latest.write_bytes(b"changed")
    with pytest.raises(ValueError, match="cursor"):
        remaining(path, CFG)


@pytest.mark.parametrize(
    "stage,label,step,expected",
    [("core", "initial", 50, 9 * 1725 - 50), ("rlcd", "direct", 1250, 6 * 575 - 100)],
)
def test_resume_credits_continuation_only(tmp_path, stage, label, step, expected):
    path = tmp_path / stage
    arm = path / f"{label}-1234"
    arm.mkdir(parents=True)
    latest = arm / "latest.pt"
    latest.write_bytes(b"state")
    publish(arm / "cursor.json", {"sha256": checksum(latest), "step": step})
    assert remaining(path, CFG)["decision_updates"] == expected


def test_parent_runtime_and_transitive_inputs(tmp_path, monkeypatch):
    study = {"source": "revision"}
    root = tmp_path / digest(study)
    prepare = root / "prepare"
    prepare.mkdir(parents=True)
    publish(prepare / "runtime.json", {"driver": "original"})
    publish(
        prepare / "complete.json",
        {"inputs": {"study": study, "stage": "prepare", "parents": {}}, "outputs": outputs(prepare)},
    )
    parents = verify_chain(root, "prepare", study)
    monkeypatch.setattr(run, "environment", lambda: {"driver": "changed"})
    with pytest.raises(ValueError, match="environment differs"):
        run.runtime(root / "feasibility", parents)
    publish(prepare / "runtime.json", {"driver": "changed"})
    with pytest.raises(ValueError, match="changed or incomplete"):
        verify_chain(root, "prepare", study)


def test_partial_requires_completed_prefix_and_prevents_reopening(tmp_path):
    path = tmp_path / "core"
    for name in ("initial-1234", "25M-1234"):
        arm = path / name
        arm.mkdir(parents=True)
        publish(arm / "trained.json", {})
    chosen = selected_arms(path, CFG, True)
    assert chosen == [("initial", 1234), ("25M", 1234)]
    publish(path / "partial.json", chosen)
    with pytest.raises(ValueError, match="already closed"):
        selected_arms(path, CFG, False)
    later = path / "25M-3456"
    later.mkdir()
    publish(later / "trained.json", {})
    with pytest.raises(ValueError, match="prefix"):
        selected_arms(path, CFG, True)


def test_recover_interrupted_publish(tmp_path):
    path = tmp_path / "feasibility"
    path.mkdir()
    latest = path / "latest.pt"
    latest.write_bytes(b"first")
    publish(path / "cursor.json", {"sha256": checksum(latest), "step": 50})
    temp = path / "latest.pt.tmp"
    temp.write_bytes(b"second")
    pending(latest, temp, 100)
    assert remaining(path, CFG)["mlm_positions"] == 150 * 8192
    temp.replace(latest)
    assert remaining(path, CFG)["mlm_positions"] == 100 * 8192
    assert read(path / "cursor.json")["step"] == 100


def test_demo_is_inert(monkeypatch, tmp_path, capsys):
    from mini import demo

    monkeypatch.setattr("sys.argv", ["mini.demo", str(tmp_path), "--interactive"])
    monkeypatch.setattr(demo, "guarded", lambda *_: pytest.fail("unexpected work"))
    demo.main()
    assert '"stage": "demo"' in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_expired_deadline_stops_before_work(tmp_path):
    (tmp_path / "demo-study").mkdir()
    with (
        pytest.raises(ValueError, match="stop deadline"),
        run.timed(tmp_path / "demo-study", options(), {}, {}, time.monotonic(), -1),
    ):
        pytest.fail("should not launch after stop deadline")


def launch_env(tmp_path, monkeypatch):
    base = tmp_path / "volume"
    base.mkdir()
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    monkeypatch.chdir(checkout)
    monkeypatch.setattr(run, "RESULTS", base)
    monkeypatch.setattr(run.sys, "platform", "linux")
    monkeypatch.setenv("RUNPOD_POD_ID", "synthetic")
    monkeypatch.setenv("TMUX", "fixture")
    return base


def test_guarded_launch_end_to_end_with_global_lock(tmp_path, monkeypatch):
    base = launch_env(tmp_path, monkeypatch)
    api = FakeRunpod()
    args = options(execute=True, approved_usd=5, spent=1)
    job = run.budget(args, CFG)
    with run.guarded(args, base / "first", job, api.client()) as (common, _, limit):
        assert 0 < limit <= 590
        assert unix(api.pod["stopAt"]) == common["stop_at"]
        with pytest.raises(BlockingIOError), run.guarded(args, base / "second", job, FakeRunpod().client()):
            pytest.fail("overlapping revision")
    assert api.stopped
    # Twenty percent covers GPU time as well as fees.
    with pytest.raises(ValueError, match="no later than"):
        run.guarded(args, base / "third", job, FakeRunpod(stop_in=4 * 3600 / 1.2 + 60).client()).__enter__()
    # The next launch charges the first attempt at least its worst case, even if the operator says 0.
    args = options(execute=True, approved_usd=5, spent=0)
    with run.guarded(args, base / "second", run.budget(args, CFG), FakeRunpod().client()):
        assert args.spent >= 1


def test_overrun_blocks_even_a_higher_stage_ceiling(tmp_path, monkeypatch):
    base = launch_env(tmp_path, monkeypatch)
    monkeypatch.setattr(run, "settle", lambda *_: _raise("review the last overrun"))
    args = options(stage="core", approved_usd=10, spent=5.1, open_final=True)
    with (
        pytest.raises(ValueError, match="review the last overrun"),
        run.guarded(args, base / "study", run.budget(args, CFG), FakeRunpod().client()),
    ):
        pytest.fail("unreviewed overrun")


def _raise(message):
    raise ValueError(message)


def test_core_forecast_reserves_evaluation_in_addition_to_validation(tmp_path):
    timing = {"positions_s": 10000, "update_s": 0.1, "validation_s": 10, "development_and_report_s": 2}
    args = options(stage="core", approved_usd=10, storage=0.25)
    estimate = core_projection(CFG, timing, args, {"estimated_gpu_usd": 0.1})
    assert estimate["mlm_positions"] == 23363584 and estimate["decision_updates"] == 8 * 1725
    assert estimate["evaluation_s"] == 180 and estimate["validation_s"] == 270
    seconds = 23363584 / 10000 + 8 * 1725 * 0.1 + 180 + 270 + 120 + 120
    assert estimate["seconds"] == pytest.approx(seconds)
    assert estimate["cumulative_usd"] == pytest.approx(1.1 + 1.2 * (seconds / 3600 + 0.25))
    over = core_projection(CFG, timing, options(rate=20), {"estimated_gpu_usd": 1})
    assert over["status"] == "over proposed ceiling"
    path = tmp_path / "study" / "core"
    path.mkdir(parents=True)
    (path.parent / "feasibility").mkdir()
    publish(path.parent / "feasibility" / "timing.json", timing)
    Budget(path, CFG, args, {"stage": "core"}, time.monotonic(), 5000)
    assert read(path.parent / "ledger.jsonl")["rates"]["evaluation_s"] == 450

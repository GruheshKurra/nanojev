"""Offline stage-marker fixtures for the authorised pod test suite."""

import json

import pytest
import yaml

from legacy.scripts import check_gates, legacy_stage
from legacy.scripts.legacy_stage import verify


@pytest.fixture
def legacy(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "legacy/scripts").mkdir(parents=True)
    for file in ("uv.lock", "pyproject.toml", "legacy/scripts/check_gates.py"):
        (tmp_path / file).write_text("fixture")
    (tmp_path / "legacy/scripts/run_all.sh").write_text(
        'stage "recast" foo\nstage "baseline_opendecider" bar\nstage "gate_a" baz\n'
    )
    root = tmp_path / "artifacts"
    results = tmp_path / "results"
    (root / "decisions").mkdir(parents=True)
    results.mkdir()
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump({"paths": {"root": str(root), "results": str(results)}, "data": {"teachers": []}})
    )
    return config, root / "decisions/recast.jsonl", results


def test_verified_prefix_and_optional_skip(legacy):
    config, recast, results = legacy
    count, parent, _ = verify(config).split()
    assert count == "0"
    with pytest.raises(ValueError, match="empty"):
        verify(config, "recast", parent)
    recast.write_text("example")
    tip = verify(config, "recast", parent)
    with pytest.raises(ValueError, match="parent"):
        verify(config, "baseline_opendecider", parent, skipped=True)
    tip = verify(config, "baseline_opendecider", tip, skipped=True)
    assert verify(config).split() == ["2", tip, "skipped"]
    with pytest.raises(ValueError, match="cannot skip"):
        verify(config, "gate_a", tip, skipped=True)
    (results / "gate_A.json").write_text('{"passed":false}')
    tip = verify(config, "gate_a", tip)
    assert verify(config).split() == ["3", tip, "skipped"]
    marker = recast.parents[1] / "stage_done_v3/gate_a.json"
    data = json.loads(marker.read_text())
    data["parent"] = "stale"
    marker.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="stale"):
        verify(config)


@pytest.mark.parametrize("change", ["config", "source", "output", "extra", "missing"])
def test_legacy_rejects_stale_or_partial_roots(legacy, change):
    config, recast, results = legacy
    parent = verify(config).split()[1]
    recast.write_text("example")
    (results / "gate_A.json").write_text("later stage")
    with pytest.raises(ValueError, match="no resumable stage"):
        verify(config)
    (results / "gate_A.json").unlink()
    verify(config, "recast", parent)
    if change == "config":
        config.write_text(config.read_text() + "seed: 9\n")
    elif change == "source":
        (config.parent / "legacy/scripts/check_gates.py").write_text("different source")
    elif change == "output":
        recast.write_text("changed")
    elif change == "extra":
        (results / "baseline_laya-td.json").write_text("unexpected")
    else:
        recast.rename(recast.with_suffix(".moved"))
    with pytest.raises(ValueError):
        verify(config)


def test_next_stage_resumes_in_place_and_seals_leftovers(legacy):
    config, recast, results = legacy
    parent = verify(config).split()[1]
    recast.write_text("partial")
    stale = recast.with_name("recast.jsonl.tmp")
    stale.write_text("crashed write")
    assert verify(config).split()[0] == "0"
    recast.write_text("rerun")
    tip = verify(config, "recast", parent)
    marker = json.loads((recast.parents[1] / "stage_done_v3/recast.json").read_text())
    assert set(marker["files"]) == {str(recast), str(stale)}
    (results / "baseline_opendecider-nano.json").write_text("failed attempt")
    assert verify(config).split()[:2] == ["1", tip]


def test_mini_scripts_do_not_change_legacy_identity(legacy):
    config, _, _ = legacy
    before = legacy_stage.identity(config)
    (config.parent / "legacy/scripts/mini_watch.py").write_text("mini only")
    assert legacy_stage.identity(config) == before
    (config.parent / "legacy/scripts/other.py").write_text("legacy")
    assert legacy_stage.identity(config) != before


def test_sealed_outputs_are_not_rehashed_when_unchanged(legacy, monkeypatch):
    config, recast, _ = legacy
    parent = verify(config).split()[1]
    recast.write_text("example")
    verify(config, "recast", parent)
    hashed = []
    digest = legacy_stage.digest
    monkeypatch.setattr(legacy_stage, "digest", lambda path: hashed.append(path) or digest(path))
    verify(config)
    assert recast not in hashed


def gates(monkeypatch, files):
    monkeypatch.setattr(check_gates, "read", lambda _, name: files[name])


def test_gate_0_needs_throughput_and_the_laya_reproduction(monkeypatch):
    cfg = {"gates": {"laya_reported_accuracy": 0.766, "laya_tolerance_points": 1.0}}
    files = {"throughput.json": {"tokens_per_s": 1e5, "hours_for_budget": 3.0}}
    gates(monkeypatch, {**files, "baseline_laya-td.json": {"accuracy": 0.770}})
    assert check_gates.gate_0(cfg)[0]
    gates(monkeypatch, {**files, "baseline_laya-td.json": {"accuracy": 0.74}})
    passed, detail = check_gates.gate_0(cfg)
    assert not passed and detail["laya_gap_points"] == pytest.approx(2.6)


def test_gate_c_reads_the_gate_half_of_validation(monkeypatch):
    run = {
        "val": {"accuracy": 0.9},
        "gate": {"accuracy": 0.55},
        "gate_zero_shot": {"accuracy": 0.4},
        "gate_cases": 30,
    }
    gates(monkeypatch, {"decision_control_td.json": run})
    passed, detail = check_gates.gate_c({"gates": {"control_min_accuracy": 0.6}})
    assert not passed
    assert detail["control_zero_shot_gate_accuracy"] == 0.4


def write(path, text="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_crashed_training_resumes_and_seals_in_place(legacy):
    config, _, results = legacy
    root = config.parent / "artifacts"
    (config.parent / "legacy/scripts/run_all.sh").write_text(
        'stage "train_control" a\nstage "td_finetune_control" b\nstage "eval_control" c\n'
    )
    parent = verify(config).split()[1]
    run = root / "decision/control"
    for name in ("latest.pt", "latest.tmp"):
        write(run / name)
    write(results / "decision_control.jsonl")
    assert verify(config).split()[0] == "0"
    write(root / "decision/control_td/latest.pt")
    with pytest.raises(ValueError, match="no resumable stage"):
        verify(config)
    (root / "decision/control_td/latest.pt").unlink()
    for name in ("final.pt", "best.pt"):
        write(run / name)
    write(results / "decision_control.json")
    tip = verify(config, "train_control", parent)
    marker = json.loads((root / "stage_done_v3/train_control.json").read_text())
    assert str(run / "latest.tmp") in marker["files"]
    write(root / "decision/control_td/latest.pt")
    assert verify(config).split()[:2] == ["1", tip]
    write(run / "latest.tmp", "changed")
    with pytest.raises(ValueError, match="stale"):
        verify(config)


def test_retried_jevbench_attempts_are_sealed(legacy):
    config, _, results = legacy
    root = config.parent / "artifacts"
    (config.parent / "legacy/scripts/run_all.sh").write_text('stage "eval_control" c\n')
    parent = verify(config).split()[1]
    write(root / "jevbench/control-1/partial.jsonl")
    assert verify(config).split()[0] == "0"
    raw = root / "jevbench/control-2"
    for tier in ("easy", "hard", "original"):
        write(raw / f"{tier}-results.jsonl")
    write(results / "jevbench_control.json", json.dumps({"runner_output": str(raw)}))
    for name in ("typed_decisions", "probes", "general"):
        write(results / f"{name}_control.json")
    for dev in ("cuda", "cpu"):
        write(results / f"latency_control_{dev}.json")
    tip = verify(config, "eval_control", parent)
    assert verify(config).split()[:2] == ["1", tip]


def test_trim_log_drops_replayed_rows_and_a_torn_line(tmp_path):
    from pretrain.train import trim_log

    log = tmp_path / "log.jsonl"
    log.write_text('{"step": 1, "loss": NaN}\n{"step": 2}\n{"step": 3}\n{"step": 4')
    trim_log(log, 2)
    assert log.read_text() == '{"step": 1, "loss": NaN}\n{"step": 2}\n'
    trim_log(tmp_path / "missing.jsonl", 0)

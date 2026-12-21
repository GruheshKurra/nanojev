"""Check one phase gate from the result files. Exits 1 if it fails, which stops run_all.sh, unless --report_only.

The results stay on disk, so a gate failure can be read and the threshold argued about before anything reruns.
"""

import argparse
import json
import math

from nanojev.config import load_config, results_dir
from nanojev.utils import write_json


def read(cfg, name):
    return json.loads((results_dir(cfg) / name).read_text())


def gate_0(cfg):
    # The Laya reproduction runs before any training, so a broken scorer costs minutes and not days.
    throughput = read(cfg, "throughput.json")
    laya = read(cfg, "baseline_laya-td.json")["accuracy"]
    g = cfg["gates"]
    gap = 100 * abs(laya - g["laya_reported_accuracy"])
    fast = all(math.isfinite(throughput[k]) and throughput[k] > 0 for k in ("tokens_per_s", "hours_for_budget"))
    return fast and gap <= g["laya_tolerance_points"], {
        "tokens_per_s": throughput["tokens_per_s"],
        "hours_for_budget": throughput["hours_for_budget"],
        "laya_td_accuracy": laya,
        "laya_reported_accuracy": g["laya_reported_accuracy"],
        "laya_gap_points": gap,
        "laya_tolerance_points": g["laya_tolerance_points"],
    }


def gate_a(cfg):
    gap = read(cfg, "probe.json")["glue_gap_points"]
    return gap <= cfg["gates"]["glue_gap_points_max"], {"glue_gap_points": gap}


def gate_b(cfg):
    calibration, contamination = read(cfg, "teacher_calibration.json"), read(cfg, "contamination.json")
    passed = calibration["passed"] and contamination["passed"]
    return passed, {"teachers": calibration["teachers"], "contamination_hits": contamination["total_hits"]}


def gate_c(cfg):
    # Validation only: the gate half is disjoint from the half that picks best.pt, and the test split stays unscored
    # until training ends. The threshold is a test-split figure used as a sanity bar.
    run = read(cfg, "decision_control_td.json")
    accuracy = run["gate"]["accuracy"]
    return 1 >= accuracy >= cfg["gates"]["control_min_accuracy"], {
        "control_td_gate_accuracy": accuracy,
        "control_zero_shot_gate_accuracy": run["gate_zero_shot"]["accuracy"],
        "gate_cases": run["gate_cases"],
        "minimum": cfg["gates"]["control_min_accuracy"],
    }


GATES = {"0": gate_0, "A": gate_a, "B": gate_b, "C": gate_c}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--gate", required=True, choices=sorted(GATES))
    parser.add_argument("--report_only", action="store_true", help="record the result but never stop the run")
    args = parser.parse_args()
    cfg = load_config(args.config)
    passed, detail = GATES[args.gate](cfg)
    write_json(results_dir(cfg) / f"gate_{args.gate}.json", {"passed": passed, **detail})
    print(f"Gate {args.gate}: {'PASS' if passed else 'FAIL'}\n{json.dumps(detail, indent=2)}")
    raise SystemExit(0 if passed or args.report_only else 1)


if __name__ == "__main__":
    main()

"""Check one phase gate from the result files. Exits 1 if it fails, which stops run_all.sh, unless --report_only.

The results stay on disk, so a gate failure can be read and the threshold argued about before anything reruns.
"""

import argparse
import json

from nanojev.config import load_config, results_dir
from nanojev.utils import write_json


def read(cfg, name):
    return json.loads((results_dir(cfg) / name).read_text())


def gate_0(cfg):
    g = cfg["gates"]
    accuracy = read(cfg, "baseline_laya-td.json")["accuracy"]
    gap = 100 * abs(accuracy - g["laya_reported_accuracy"])
    throughput = read(cfg, "throughput.json")
    return gap <= g["laya_tolerance_points"], {
        "laya_td_measured": accuracy,
        "laya_td_reported": g["laya_reported_accuracy"],
        "gap_points": gap,
        "tokens_per_s": throughput["tokens_per_s"],
        "hours_for_budget": throughput["hours_for_budget"],
    }


def gate_a(cfg):
    gap = read(cfg, "probe.json")["glue_gap_points"]
    return gap <= cfg["gates"]["glue_gap_points_max"], {"glue_gap_points": gap}


def gate_b(cfg):
    calibration, contamination = read(cfg, "teacher_calibration.json"), read(cfg, "contamination.json")
    passed = calibration["passed"] and contamination["passed"]
    return passed, {"teachers": calibration["teachers"], "contamination_hits": contamination["total_hits"]}


def gate_c(cfg):
    # The threshold comes from models fine-tuned on typed-decisions, so the fine-tuned control is what it applies to.
    accuracy = read(cfg, "typed_decisions_control_td.json")["accuracy"]
    return accuracy >= cfg["gates"]["control_min_accuracy"], {
        "control_td_accuracy": accuracy,
        "control_zero_shot_accuracy": read(cfg, "typed_decisions_control.json")["accuracy"],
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

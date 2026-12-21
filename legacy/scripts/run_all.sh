#!/usr/bin/env bash
# Resume a verified prefix. Unsealed outputs of the next stage are kept and that stage reruns or resumes;
# any other unsealed output stops the run.
# A failed gate stops the run before more GPU time is spent.
# Usage: legacy/scripts/run_all.sh legacy/configs/poc.yaml
set -euo pipefail

config=$1
case "$config" in
  legacy/configs/smoke.yaml|legacy/configs/poc.yaml|legacy/configs/full.yaml) ;;
  *) echo "Legacy configs only. Use python -m mini.run for the small study." >&2; exit 2 ;;
esac
export HF_HOME=/workspace/hf
export TOKENIZERS_PARALLELISM=true
export PYTHONPATH=.
py=.venv/bin/python
vllm=.venv-vllm/bin/python

root=$($py -c "from nanojev.config import load_config; print(load_config('$config')['paths']['root'])")
teachers=$($py -c "from nanojev.config import load_config; print(' '.join(t['name'] for t in load_config('$config')['data']['teachers']))")
mkdir -p "$root"
exec 9<"$root"
flock -n 9 || { echo "Legacy run directory is in use or unavailable" >&2; exit 1; }
verified=$($py legacy/scripts/legacy_stage.py "$config")
read -r completed parent optional <<< "$verified"

total=$(grep -c '^stage "' "$0")
index=0
stage() {
  local name=$1
  shift
  index=$((index + 1))
  if (( index <= completed )); then
    local status=complete
    if [[ $name == baseline_opendecider ]]; then status=$optional; fi
    echo "[stage $index of $total] $name: verified $status"
    return
  fi
  echo
  echo "[stage $index of $total] $name, started $(date '+%H:%M:%S')"
  local flags=()
  if [[ $name == baseline_opendecider ]]; then
    if ! "$@"; then
      echo "Optional OpenDecider baseline failed and was skipped" >&2
      flags=(--skipped)
    fi
  else
    "$@"
  fi
  parent=$($py legacy/scripts/legacy_stage.py "$config" --stage "$name" --parent "$parent" "${flags[@]}")
  echo "[stage $index of $total] $name, finished $(date '+%H:%M:%S')"
}

evaluate() {
  local name=$1
  $py -m legacy.evals.typed_decisions --config "$config" --name "$name"
  $py -m legacy.evals.general --config "$config" --name "$name"
  $py -m legacy.evals.probes --config "$config" --name "$name"
  $py -m legacy.evals.jevbench_adapter --config "$config" --name "$name"
  $py -m legacy.evals.latency --config "$config" --name "$name" --device cuda
  $py -m legacy.evals.latency --config "$config" --name "$name" --device cpu
}

label_teachers() {
  for teacher in $teachers; do
    $vllm -m legacy.data.teacher_label --config "$config" --teacher "$teacher"
  done
}

ablations() {
  # E4 runs on the control so that a backbone problem cannot be mistaken for a component effect.
  for flag in no_consistency no_rlcd hard_only shared_budget; do
    $py -m decision.train --config "$config" --backbone control --name "control_$flag" "--$flag"
    $py -m legacy.evals.typed_decisions --config "$config" --name "control_$flag"
    $py -m legacy.evals.probes --config "$config" --name "control_$flag"
  done
}

td_finetune() {
  # Arguments: backbone, the general run to start from, the new run's name.
  local backbone=$1 start=$2 name=$3
  $py -m decision.train --config "$config" --variant td --backbone "$backbone" --name "$name" \
    --init "$root/decision/$start/final.pt"
}

evaluate_td() {
  local name=$1
  $py -m legacy.evals.typed_decisions --config "$config" --name "$name"
  $py -m legacy.evals.probes --config "$config" --name "$name"
}

# Phase 0: cheap checks first, so a broken scorer costs minutes and not days. Gate 0 needs the Laya reproduction.
stage "baseline_laya_td" .venv-laya/bin/python -m legacy.evals.baselines --config "$config" --system laya-td
stage "baseline_opendecider" .venv-opendecider/bin/python -m legacy.evals.baselines --config "$config" --system opendecider-nano
stage "tokenize_shards" $py -m pretrain.tokenize_shards --config "$config"
stage "throughput" $py -m pretrain.train --config "$config" --throughput_steps 200
stage "gate_0" $py legacy/scripts/check_gates.py --config "$config" --gate 0

# Decision data.
stage "recast" $py -m legacy.data.recast --config "$config"
stage "synth_generate" $vllm -m legacy.data.synth_generate --config "$config"
stage "teacher_label" label_teachers
stage "calibrate" $py -m legacy.data.calibrate --config "$config"
stage "build_train" $py -m legacy.data.build_train --config "$config"
stage "contamination" $py -m legacy.data.contamination --config "$config"
stage "gate_b" $py legacy/scripts/check_gates.py --config "$config" --gate B

# Control before pretraining: it needs no pretraining, and a broken pipeline should show up before hours are spent.
# Gate C reads validation only. No model of mine is scored on the test split until training ends.
stage "train_control" $py -m decision.train --config "$config" --backbone control --name control
stage "td_finetune_control" td_finetune control control control_td
stage "gate_c" $py legacy/scripts/check_gates.py --config "$config" --gate C

# Phase A: pretraining from random weights. Gate A only reports: PRD section 13 says the decision work continues
# if it fails, and the backbone gap is the number this run exists to measure.
stage "pretrain" $py -m pretrain.train --config "$config"
stage "probe" $py -m pretrain.probe --config "$config"
stage "gate_a" $py legacy/scripts/check_gates.py --config "$config" --gate A --report_only

stage "train_general" $py -m decision.train --config "$config" --backbone scratch --name general
stage "td_finetune" td_finetune scratch general td
stage "eval_control" evaluate control
stage "eval_general" evaluate general
stage "eval_control_td" evaluate_td control_td
stage "eval_td" evaluate_td td
stage "ablations" ablations
stage "report" $py legacy/scripts/make_figures.py --config "$config"

echo
echo "pipeline finished. Results are in results/. Stop the pod now if nothing else needs it."

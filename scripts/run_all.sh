#!/usr/bin/env bash
# The whole pipeline for one config. Finished stages are skipped, so rerunning continues where it stopped.
# A failed gate stops the run before more GPU time is spent.
# Usage: scripts/run_all.sh configs/poc.yaml
set -euo pipefail

config=$1
export HF_HOME=/workspace/hf
export TOKENIZERS_PARALLELISM=true
export PYTHONPATH=.
py=.venv/bin/python
vllm=.venv-vllm/bin/python

root=$($py -c "from nanojev.config import load_config; print(load_config('$config')['paths']['root'])")
teachers=$($py -c "from nanojev.config import load_config; print(' '.join(t['name'] for t in load_config('$config')['data']['teachers']))")
markers="$root/stage_done"
mkdir -p "$markers"

total=$(grep -c '^stage "' "$0")
index=0
stage() {
  local name=$1
  shift
  index=$((index + 1))
  if [ -e "$markers/$name" ]; then
    echo "[stage $index of $total] $name: already done"
    return
  fi
  echo
  echo "[stage $index of $total] $name, started $(date '+%H:%M:%S')"
  "$@"
  touch "$markers/$name"
  echo "[stage $index of $total] $name, finished $(date '+%H:%M:%S')"
}

evaluate() {
  local name=$1
  $py -m evals.typed_decisions --config "$config" --name "$name"
  $py -m evals.general --config "$config" --name "$name"
  $py -m evals.probes --config "$config" --name "$name"
  $py -m evals.jevbench_adapter --config "$config" --name "$name"
  $py -m evals.latency --config "$config" --name "$name" --device cuda
  $py -m evals.latency --config "$config" --name "$name" --device cpu
}

label_teachers() {
  for teacher in $teachers; do
    $vllm -m data.teacher_label --config "$config" --teacher "$teacher"
  done
}

ablations() {
  # E4 runs on the control so that a backbone problem cannot be mistaken for a component effect.
  for flag in no_consistency no_rlcd hard_only shared_budget; do
    $py -m decision.train --config "$config" --backbone control --name "control_$flag" "--$flag"
    $py -m evals.typed_decisions --config "$config" --name "control_$flag"
    $py -m evals.probes --config "$config" --name "control_$flag"
  done
}

td_finetune() {
  # Arguments: backbone, the general run to start from, the new run's name.
  local backbone=$1 start=$2 name=$3
  $py -m decision.train --config "$config" --variant td --backbone "$backbone" --name "$name" \
    --init "$root/decision/$start/final.pt"
  $py -m evals.typed_decisions --config "$config" --name "$name"
  $py -m evals.probes --config "$config" --name "$name"
}

opendecider_baseline() {
  # No gate reads this result, so a failure here must not stop the run.
  .venv-opendecider/bin/python -m evals.baselines --config "$config" --system opendecider-nano \
    || echo "OpenDecider baseline failed; continuing, because no gate depends on it"
}

# Phase 0: cheap checks first, so a broken scorer costs minutes and not days.
stage "baseline_laya_td" .venv-laya/bin/python -m evals.baselines --config "$config" --system laya-td
stage "baseline_opendecider" opendecider_baseline
stage "tokenize_shards" $py -m pretrain.tokenize_shards --config "$config"
stage "throughput" $py -m pretrain.train --config "$config" --throughput_steps 200
stage "gate_0" $py scripts/check_gates.py --config "$config" --gate 0

# Decision data.
stage "recast" $py -m data.recast --config "$config"
stage "synth_generate" $vllm -m data.synth_generate --config "$config"
stage "teacher_label" label_teachers
stage "calibrate" $py -m data.calibrate --config "$config"
stage "build_train" $py -m data.build_train --config "$config"
stage "contamination" $py -m data.contamination --config "$config"
stage "gate_b" $py scripts/check_gates.py --config "$config" --gate B

# Control before pretraining: it needs no pretraining, and a broken pipeline should show up before hours are spent.
stage "train_control" $py -m decision.train --config "$config" --backbone control --name control
stage "eval_control" evaluate control
stage "td_finetune_control" td_finetune control control control_td
stage "gate_c" $py scripts/check_gates.py --config "$config" --gate C

# Phase A: pretraining from random weights. Gate A only reports: PRD section 13 says the decision work continues
# if it fails, and the backbone gap is the number this run exists to measure.
stage "pretrain" $py -m pretrain.train --config "$config"
stage "probe" $py -m pretrain.probe --config "$config"
stage "gate_a" $py scripts/check_gates.py --config "$config" --gate A --report_only

stage "train_general" $py -m decision.train --config "$config" --backbone scratch --name general
stage "eval_general" evaluate general
stage "td_finetune" td_finetune scratch general td
stage "ablations" ablations
stage "report" $py scripts/make_figures.py --config "$config"

echo
echo "pipeline finished. Results are in results/. Stop the pod now if nothing else needs it."

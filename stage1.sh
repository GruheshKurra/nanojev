#!/usr/bin/env bash
# 6 arms x 3 fine-tuning seeds under the frozen config. PREFIX names the runs; EXTRA adds finetune.py flags.
# Stage 1: defaults. Policy experiment: PREFIX=ft2 EXTRA=--policy, then PREFIX=ft2rep EXTRA='--repeat 2' ARMS=1b. Seed-major order, so each seed covers every arm.
# PY overrides the interpreter, e.g. PY=/root/venv/bin/python on a GPU pod.
cd "$(dirname "$0")"
PY=${PY:-"conda run -n nanojev --no-capture-output python"}
declare -A BACKBONE=([0tok]=runs/pt1b/step_0.pt [10m]=runs/pt1b-10m/final.pt [100m]=runs/pt1b/step_3051.pt
                     [300m]=runs/pt1b/step_9155.pt [1b]=runs/pt1b/final.pt [ettin]=ettin)
for seed in ${SEEDS:-0 1 2}; do
  for arm in ${ARMS:-0tok 10m 100m 300m 1b ettin}; do
    name=${PREFIX:-ft1}-$arm-s$seed
    [[ -f runs/$name/predictions.json ]] && continue
    echo "$(date '+%H:%M') start $name"
    $PY finetune.py --name $name --backbone ${BACKBONE[$arm]} --seed $seed $EXTRA > runs/$name.log 2>&1 \
      || echo "$(date '+%H:%M') FAILED $name"
  done
done
echo "$(date '+%H:%M') all done"

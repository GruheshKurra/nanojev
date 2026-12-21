#!/usr/bin/env bash
# Start a command in a named tmux session with a log file.
# Usage: legacy/scripts/tmux_job.sh poc legacy/scripts/run_all.sh legacy/configs/poc.yaml
set -euo pipefail

name=$1
shift
[[ $name =~ ^[A-Za-z0-9_-]+$ ]] || { echo "session name: letters, digits, - or _ only" >&2; exit 2; }
mkdir -p logs
# printf %q keeps each argument's quoting when the command is rebuilt as shell text.
command=$(printf '%q ' "$@")
tmux new-session -d -s "$name" "set -o pipefail; $command 2>&1 | tee -a logs/$name.log; code=\$?; echo; echo job ended with code \$code; exec bash"
echo "watch it:     tmux attach -t $name"
echo "read only:    tmux attach -r -t $name"
echo "log file:     logs/$name.log"

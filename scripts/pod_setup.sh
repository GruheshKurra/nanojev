#!/usr/bin/env bash
# Run once on a fresh pod, from the repo root. Makes the environments and runs the unit tests.
#   .venv            training and evals (torch 2.8.0, CUDA 12.8)
#   .venv-vllm       teacher model; vLLM pins its own torch
#   .venv-laya       Laya baseline
#   .venv-opendecider  OpenDecider baseline; it needs transformers 5
set -euo pipefail

export HF_HOME=/workspace/hf
export UV_CACHE_DIR=/workspace/uv-cache
JEVBENCH_REF=609a664e81f46e03731600bd7bd9f1b7a61257c5

command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux)
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h /workspace | tail -1

uv sync --locked --group dev --extra tracking

uv venv .venv-vllm --python 3.12
uv pip install --python .venv-vllm/bin/python vllm datasets pyyaml tqdm

# The repo pins neither baseline package. The first setup records the version it installed, and every later setup
# installs exactly that version or stops.
versions=/workspace/baseline_versions.txt
baseline() {
  local venv=$1 package=$2 spec installed
  spec=$(grep "^$package==" "$versions" 2>/dev/null || echo "$package")
  uv venv "$venv" --python 3.12
  uv pip install --python "$venv/bin/python" "$spec" datasets pyyaml tqdm numpy
  installed="$package==$("$venv/bin/python" -c "from importlib.metadata import version; print(version('$package'))")"
  if [[ $spec == *==* && $spec != "$installed" ]]; then
    echo "$package: recorded $spec but installed $installed" >&2
    exit 1
  fi
  [[ $spec == *==* ]] || echo "$installed" >> "$versions"
  echo "$installed (recorded in $versions)"
}
baseline .venv-laya laya
baseline .venv-opendecider opendecider

if [ ! -d /workspace/jevbench ]; then
  git clone https://github.com/fstandhartinger/jevbench.git /workspace/jevbench
fi
git -C /workspace/jevbench fetch --quiet origin
git -C /workspace/jevbench checkout --quiet "$JEVBENCH_REF"

.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
# Legacy and shared tests only.
.venv/bin/python -m pytest -q tests/test_legacy_stage.py tests/test_pipeline.py tests/test_format.py \
  tests/test_losses.py tests/test_metrics.py tests/test_model.py
.venv/bin/ruff check . || echo "lint warnings above; they do not stop setup"
echo "setup finished"

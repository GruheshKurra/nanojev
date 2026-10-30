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

uv sync --group dev

uv venv .venv-vllm --python 3.12
uv pip install --python .venv-vllm/bin/python vllm datasets pyyaml tqdm

uv venv .venv-laya --python 3.12
uv pip install --python .venv-laya/bin/python laya datasets pyyaml tqdm numpy

uv venv .venv-opendecider --python 3.12
uv pip install --python .venv-opendecider/bin/python opendecider datasets pyyaml tqdm numpy

if [ ! -d /workspace/jevbench ]; then
  git clone https://github.com/fstandhartinger/jevbench.git /workspace/jevbench
fi
git -C /workspace/jevbench fetch --quiet origin
git -C /workspace/jevbench checkout --quiet "$JEVBENCH_REF"

.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
.venv/bin/python -m pytest -q
.venv/bin/ruff check . || echo "lint warnings above; they do not stop setup"
echo "setup finished"

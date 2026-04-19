#!/usr/bin/env bash
# Bootstrap venv with setuptools, wheel, hatchling, psutil, numpy, and torch + cu126
# so flash-attn/causal-conv1d and phonikud (git) can be built with --no-build-isolation.
set -e
cd "$(cd "$(dirname "$0")" && pwd)"
# Avoid hardlink warning when cache and .venv are on different filesystems
export UV_LINK_MODE=copy
uv venv --python 3.12
uv pip install setuptools wheel hatchling psutil numpy
uv pip install --index-url https://download.pytorch.org/whl/cu126 \
  torch torchaudio
uv lock
uv sync
# DiffMamba backend (required for inference/training)
if [ ! -d "DiffMamba" ]; then
  git clone https://github.com/maxmelichov/DiffMamba.git
fi
cd DiffMamba && uv pip install -e . && cd ..

# Verify torch with CUDA
uv run python -c "
import torch
print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())
assert torch.cuda.is_available(), 'CUDA not available'
"

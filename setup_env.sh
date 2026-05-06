#!/bin/bash
# Environment setup for NYU BigPurple HPC
# Run once: bash setup_env.sh

set -e

echo "=== Setting up pixels-comp environment ==="

module load anaconda3/gpu
module load cuda/12.6

ENV_PATH="/gpfs/data/schultebrauckslab/Users/yadavj02/conda_envs/pixels-comp"

conda create -p "${ENV_PATH}" python=3.11 -y
source activate "${ENV_PATH}"

# PyTorch (CUDA 12.6)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# Core ML
pip install transformers==4.57.6 peft==0.18.1 bitsandbytes accelerate datasets

# Utilities
pip install pandas numpy pillow tqdm

# Flash attention for A100
pip install flash-attn --no-build-isolation

echo "=== Done ==="

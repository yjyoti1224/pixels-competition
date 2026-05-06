#!/bin/bash
#SBATCH --job-name=pixels-infer
#SBATCH --partition=a100_long
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/infer_%j.log
#SBATCH --error=logs/infer_%j.err

set -e

module load anaconda3/gpu
module load cuda/12.6

ENV_PATH="/gpfs/data/schultebrauckslab/Users/yadavj02/conda_envs/pixels-comp"
source activate "${ENV_PATH}"

PROJECT_DIR="/gpfs/data/schultebrauckslab/Users/yadavj02/DL/pixels-competition"
cd "${PROJECT_DIR}"

mkdir -p output

echo "=== Starting inference ==="
python -u inference.py

echo "=== Inference complete ==="

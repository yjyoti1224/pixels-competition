#!/bin/bash
#SBATCH --job-name=pixels-train
#SBATCH --partition=a100_long
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/train_%j.log
#SBATCH --error=logs/train_%j.err

set -e

module load anaconda3/gpu
module load cuda/12.6

ENV_PATH="/gpfs/data/schultebrauckslab/Users/yadavj02/conda_envs/pixels-comp"
source activate "${ENV_PATH}"

PROJECT_DIR="/gpfs/data/schultebrauckslab/Users/yadavj02/DL/pixels-competition"
cd "${PROJECT_DIR}"

mkdir -p logs checkpoints output

# Clean old checkpoints from previous runs (avoid mixing in ensemble)
rm -rf checkpoints/checkpoint-* checkpoints/final_adapter
echo "Cleaned old checkpoints"

echo "=== Environment Check ==="
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"

echo "=== GPU Info ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "=== Start: $(date) ==="

echo ""
echo "=== TRAINING ==="
python -u train.py

echo ""
echo "=== INFERENCE ==="
python -u inference.py

echo ""
echo "=== Done: $(date) ==="
echo "Submission at: ${PROJECT_DIR}/output/submission.csv"

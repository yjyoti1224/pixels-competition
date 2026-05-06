#!/bin/bash
#SBATCH --job-name=pixels-r8b
#SBATCH --partition=a100_long
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/r8b_%j.log
#SBATCH --error=logs/r8b_%j.err

set -e

module load anaconda3/gpu
module load cuda/12.6

ENV_PATH="/gpfs/data/schultebrauckslab/Users/yadavj02/conda_envs/pixels-comp"
source activate "${ENV_PATH}"

PROJECT_DIR="/gpfs/data/schultebrauckslab/Users/yadavj02/DL/pixels-competition"
cd "${PROJECT_DIR}"

mkdir -p logs checkpoints_r8b output_r8b

echo "=== Environment Check ==="
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"

echo "=== GPU Info ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "=== Start: $(date) ==="

echo ""
echo "=== TRAINING (Run 8b — train+val combined) ==="
python -u train_r8b.py

echo ""
echo "=== INFERENCE (Run 8b — test only) ==="
python -u inference_r8b.py

echo ""
echo "=== Done: $(date) ==="
echo "Submission at: ${PROJECT_DIR}/output_r8b/submission.csv"

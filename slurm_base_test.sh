#!/bin/bash
#SBATCH --job-name=base-test
#SBATCH --partition=a100_dev
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/base_%j.log
#SBATCH --error=logs/base_%j.err

module load anaconda3/gpu
module load cuda/12.6

source activate /gpfs/data/schultebrauckslab/Users/yadavj02/conda_envs/pixels-comp

cd /gpfs/data/schultebrauckslab/Users/yadavj02/DL/pixels-competition

python -u test_base.py

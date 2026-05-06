#!/bin/bash
# Deploy project to NYU BigPurple
# Usage: bash deploy_to_hpc.sh

set -e

REMOTE="yadavj02@bigpurple.nyumc.org"
REMOTE_DIR="/gpfs/data/schultebrauckslab/Users/yadavj02/DL/pixels-competition"
LOCAL_DIR="/Users/jyotiyadav/Desktop/pixels-competition"

echo "=== Deploying to BigPurple ==="

# Create remote directories
ssh "${REMOTE}" "mkdir -p ${REMOTE_DIR}/{logs,checkpoints,output}"

# Copy scripts
echo "Copying scripts..."
scp "${LOCAL_DIR}/config.py" \
    "${LOCAL_DIR}/utils.py" \
    "${LOCAL_DIR}/train.py" \
    "${LOCAL_DIR}/inference.py" \
    "${LOCAL_DIR}/setup_env.sh" \
    "${LOCAL_DIR}/slurm_train.sh" \
    "${LOCAL_DIR}/slurm_infer.sh" \
    "${REMOTE}:${REMOTE_DIR}/"

# Copy data (~370MB)
echo "Copying data (this may take a few minutes)..."
scp -r "${LOCAL_DIR}/data" "${REMOTE}:${REMOTE_DIR}/"

echo ""
echo "=== Deploy complete ==="
echo ""
echo "Next steps:"
echo "  ssh ${REMOTE}"
echo "  cd ${REMOTE_DIR}"
echo "  bash setup_env.sh          # first time only"
echo "  sbatch slurm_train.sh      # trains + generates submission"
echo "  squeue -u yadavj02         # check job status"
echo "  cat logs/train_*.log       # view output"
echo "  scp ${REMOTE}:${REMOTE_DIR}/output/submission.csv ~/Desktop/"

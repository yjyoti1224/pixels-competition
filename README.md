# Pixels to Predictions: DL Vision Challenge

**NYU Deep Learning (Spring 2026) Final Competition**
**Team:** J_and_J (Jyoti Yadav, Janhavi Parab)

## Task

Visual multiple-choice question answering on science images (grades 1-12). Given an image and a question with answer choices, predict the correct answer.

- **Competition:** [Pixels to Predictions](https://www.kaggle.com/competitions/pixels-to-predictions) (Kaggle InClass)
- **Metric:** Classification accuracy
- **Constraint:** SmolVLM-500M-Instruct only, max 5M trainable parameters

## Model

- **Base model:** [SmolVLM-500M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct) (Idefics3 architecture)
- **Fine-tuning:** QLoRA (4-bit NF4 quantization + LoRA adapters)
- **LoRA targets:** Attention (q, k, v, o) + MLP (gate, up, down projections)
- **Trainable parameters:** 4.78M / 502M total (0.95%)
- **Best result:** 0.79275 accuracy on public leaderboard (Rank 58)

## Key Techniques

1. **Option shuffling during training** - Randomly permute answer choice order each epoch to reduce position bias
2. **Permutation voting at inference** - Score each question with 8 shuffled orderings, aggregate log-probabilities
3. **Log-likelihood scoring** - Score answer letter tokens directly instead of generating text
4. **Chat template prompting** - Use SmolVLM's native chat format for better alignment

## Repository Structure

```
pixels-competition/
├── config.py                  # Central configuration (paths, hyperparameters)
├── config_r8a.py              # Config for Run 8a (metadata prompts)
├── config_r8b.py              # Config for Run 8b (train+val combined)
├── utils.py                   # Prompt building, scoring, parsing utilities
├── train.py                   # QLoRA fine-tuning (Run 7, best model)
├── train_r8a.py               # Training with metadata-enriched prompts
├── train_r8b.py               # Training on train+val combined
├── inference.py               # Inference with permutation voting (Run 7)
├── inference_r8a.py            # Inference for Run 8a
├── inference_r8b.py            # Inference for Run 8b
├── inference_r9.py             # 24-permutation inference (Run 9)
├── inference_logit_ensemble.py # Score-level ensemble (R7 + R8b)
├── inference_tta.py            # Test-time augmentation (horizontal flip)
├── ensemble_vote.py           # Majority vote ensemble across submissions
├── data_explore.py            # Dataset exploration and statistics
├── test_base.py               # Zero-shot baseline evaluation
├── pipeline.ipynb             # End-to-end notebook
├── create_final_report.py     # Report generation script
├── deploy_to_hpc.sh           # SCP files to BigPurple HPC
├── setup_env.sh               # Conda environment setup on HPC
├── slurm_train.sh             # SLURM job for training
├── slurm_infer.sh             # SLURM job for inference
├── slurm_r8a.sh               # SLURM job for Run 8a
├── slurm_r8b.sh               # SLURM job for Run 8b
├── slurm_r9.sh                # SLURM job for Run 9
├── slurm_logit_ensemble.sh    # SLURM job for logit ensemble
├── slurm_tta.sh               # SLURM job for TTA
├── data/
│   ├── test.csv               # Competition test set (committed)
│   └── sample_submission.csv  # Submission format (committed)
└── requirements.txt           # Python dependencies
```

## Model Weights

Fine-tuned LoRA adapter (Run 7, best model): https://huggingface.co/yjyoti001/pixels-smolvlm-500m-qlora

## Reproducing Results

### 1. Environment Setup

```bash
conda create -n pixels-comp python=3.11 -y
conda activate pixels-comp
pip install -r requirements.txt
```

### 2. Download Competition Data

```bash
kaggle competitions download -c pixels-to-predictions -p data/
unzip data/pixels-to-predictions.zip -d data/
```

### 3. Training (Run 7)

```bash
python train.py
```

Trains QLoRA adapter with option shuffling. Saves to `checkpoints/final_adapter`.

### 4. Inference

```bash
python inference.py
```

Runs 8-permutation voting on test set. Output: `output/submission.csv`.

### 5. Configuration

All hyperparameters are in `config.py`:

| Parameter | Value |
|-----------|-------|
| LoRA rank | 8 |
| LoRA alpha | 16 |
| Learning rate | 5e-5 |
| Epochs | 3 |
| Batch size (effective) | 16 |
| Quantization | 4-bit NF4, double quant |
| Permutations (inference) | 8 |
| Early stopping patience | 1 |

## Results

| Run | Description | Val Acc | Kaggle Score |
|-----|-------------|---------|--------------|
| Baseline | Zero-shot SmolVLM-500M | 0.2271 | -- |
| Run 2 | QLoRA + greedy decode | 0.6775 | 0.7264 |
| Run 7 | + Option shuffle + PermVote + MLP LoRA | 0.7424 | **0.7927** |
| Run 8a | + Metadata prompts | 0.7433 | 0.7787 |
| Run 8b | Train+val combined | -- | 0.7907 |
| Run 9 | 24 permutations | 0.7424 | 0.7927 |
| Ensemble (vote) | Majority vote R7+R8a+R8b | -- | 0.7907 |
| Ensemble (logit) | Score-level R7+R8b | 0.7557 | 0.7907 |

## Hardware

- **Training:** NVIDIA A100 80GB (NYU BigPurple HPC)
- **SLURM partition:** a100_long
- **Training time:** ~2 hours per run

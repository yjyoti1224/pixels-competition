"""
Configuration for Run 8b: Run 7 config trained on train+val combined.
Proven approach (0.7927 Kaggle) with more training data.
"""
from pathlib import Path

# ── Paths (separate from other runs) ─────────────────────────────────────
DATA_DIR = Path("data")
CHECKPOINT_DIR = Path("checkpoints_r8b")
OUTPUT_DIR = Path("output_r8b")

# ── Model ────────────────────────────────────────────────────────────────
MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"

# ── LoRA (same as Run 7) ─────────────────────────────────────────────────
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# ── Quantization ─────────────────────────────────────────────────────────
USE_4BIT = True
BNB_4BIT_QUANT_TYPE = "nf4"
USE_DOUBLE_QUANT = True

# ── Training ─────────────────────────────────────────────────────────────
NUM_TRAIN_EPOCHS = 3
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.05
WARMUP_RATIO = 0.1
LR_SCHEDULER = "cosine"
MAX_GRAD_NORM = 1.0
EVAL_STEPS = 100

PER_DEVICE_TRAIN_BATCH_SIZE = 4
PER_DEVICE_EVAL_BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 4  # effective batch = 16

# ── Inference ────────────────────────────────────────────────────────────
CHOICE_LETTERS = "ABCDEFGHIJ"
NUM_PERMUTATIONS = 8

# ── Reproducibility ──────────────────────────────────────────────────────
SEED = 42

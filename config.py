"""
Centralized configuration for Pixels to Predictions competition.
Run 7: Option shuffling + MLP LoRA + permutation voting.
"""
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────
DATA_DIR = Path("data")
CHECKPOINT_DIR = Path("checkpoints")
OUTPUT_DIR = Path("output")

# ── Model ────────────────────────────────────────────────────────────────
MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"

# ── LoRA (attention + MLP, ~4.78M trainable params) ──────────────────────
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
EARLY_STOPPING_PATIENCE = 1
EVAL_STEPS = 100

PER_DEVICE_TRAIN_BATCH_SIZE = 4
PER_DEVICE_EVAL_BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 4  # effective batch = 4*4 = 16

# ── Inference ────────────────────────────────────────────────────────────
CHOICE_LETTERS = "ABCDEFGHIJ"
NUM_PERMUTATIONS = 8  # number of shuffled orderings for permutation voting

# ── Reproducibility ──────────────────────────────────────────────────────
SEED = 42

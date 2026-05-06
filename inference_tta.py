"""
Test-Time Augmentation: Run R7 model on original + horizontally flipped images.
Average the scores for better predictions. No retraining needed.
"""
import json
import random
import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm
import torch
import numpy as np
from collections import Counter
from pathlib import Path

from transformers import AutoProcessor, AutoModelForVision2Seq, BitsAndBytesConfig
from peft import PeftModel

from config import *
from utils import build_chat_prompt

NUM_PERMS = 8
OUTPUT_DIR = Path("output_tta")

random.seed(SEED)
np.random.seed(SEED)


def load_model(adapter_path):
    print(f"Loading base model: {MODEL_ID}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=BNB_4BIT_QUANT_TYPE,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=USE_DOUBLE_QUANT,
    )
    model = AutoModelForVision2Seq.from_pretrained(
        MODEL_ID, quantization_config=bnb_config,
        device_map="auto", low_cpu_mem_usage=True,
    )
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    print(f"Loading adapter: {adapter_path}")
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    device = next(model.parameters()).device
    return model, processor, device


def score_choices(model, processor, image, prompt_text, num_choices, device):
    choice_tokens = []
    for i in range(num_choices):
        letter = CHOICE_LETTERS[i]
        tids = processor.tokenizer.encode(f" {letter}", add_special_tokens=False)
        choice_tokens.append(tids[-1])

    inputs = processor(text=[prompt_text], images=[image], return_tensors="pt")
    inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}

    with torch.inference_mode():
        logits = model(**inputs).logits[0, -1, :]
        log_probs = torch.log_softmax(logits, dim=-1)
        scores = [log_probs[tid].item() for tid in choice_tokens]

    return scores


def generate_permutations(num_choices, n_perms):
    indices = list(range(num_choices))
    perms = [indices[:]]
    seen = {tuple(indices)}
    for _ in range(n_perms * 5):
        if len(perms) >= n_perms:
            break
        perm = indices[:]
        random.shuffle(perm)
        t = tuple(perm)
        if t not in seen:
            seen.add(t)
            perms.append(perm)
    return perms


def get_scores_with_tta(model, processor, device, df, data_dir, n_perms, desc="TTA"):
    """Run permutation voting on original + flipped image, return combined scores."""
    all_scores = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=desc):
        image_orig = Image.open(data_dir / row["image_path"]).convert("RGB")
        image_flip = ImageOps.mirror(image_orig)

        choices = row["choices"] if isinstance(row["choices"], list) else json.loads(row["choices"])
        num_c = len(choices)

        perms = generate_permutations(num_c, n_perms)

        # Scores from original image
        scores_orig = np.zeros(num_c)
        for perm in perms:
            shuffled_choices = [choices[i] for i in perm]
            shuffled_row = dict(row)
            shuffled_row["choices"] = shuffled_choices
            prompt = build_chat_prompt(shuffled_row, processor, include_answer=False)
            scores = score_choices(model, processor, image_orig, prompt, num_c, device)
            for shuffled_pos, orig_idx in enumerate(perm):
                scores_orig[orig_idx] += scores[shuffled_pos]

        # Scores from flipped image
        scores_flip = np.zeros(num_c)
        for perm in perms:
            shuffled_choices = [choices[i] for i in perm]
            shuffled_row = dict(row)
            shuffled_row["choices"] = shuffled_choices
            prompt = build_chat_prompt(shuffled_row, processor, include_answer=False)
            scores = score_choices(model, processor, image_flip, prompt, num_c, device)
            for shuffled_pos, orig_idx in enumerate(perm):
                scores_flip[orig_idx] += scores[shuffled_pos]

        # Average original and flipped
        combined = scores_orig + scores_flip
        all_scores.append(combined)

    return all_scores


def main():
    print("=" * 60)
    print("TTA: Original + Horizontal Flip on R7 model")
    print(f"Permutations: {NUM_PERMS}, Augmentations: 2 (orig + flip)")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    adapter_path = CHECKPOINT_DIR / "final_adapter"
    model, processor, device = load_model(str(adapter_path))

    # Val
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    val_df["choices"] = val_df["choices"].apply(json.loads)
    truths = val_df["answer"].astype(int).tolist()

    # R7 baseline (no TTA) for comparison
    print(f"\nBaseline (no TTA) on val...")
    from inference_r9 import run_permutation_voting
    baseline_preds = run_permutation_voting(model, processor, device, val_df, DATA_DIR, NUM_PERMS, "Baseline")
    baseline_acc = sum(p == t for p, t in zip(baseline_preds, truths)) / len(truths)
    print(f"Baseline val accuracy: {baseline_acc:.4f}")

    # TTA on val
    print(f"\nTTA on val ({len(val_df)} samples)...")
    val_scores = get_scores_with_tta(model, processor, device, val_df, DATA_DIR, NUM_PERMS, "TTA-Val")
    val_preds = [int(np.argmax(s)) for s in val_scores]
    acc = sum(p == t for p, t in zip(val_preds, truths)) / len(truths)
    print(f"\nTTA val accuracy: {acc:.4f} ({sum(p == t for p, t in zip(val_preds, truths))}/{len(truths)})")
    print(f"Baseline was: {baseline_acc:.4f}")
    print(f"Difference: {acc - baseline_acc:+.4f}")

    # Test
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_df["choices"] = test_df["choices"].apply(json.loads)
    print(f"\nTTA on test ({len(test_df)} samples)...")
    test_scores = get_scores_with_tta(model, processor, device, test_df, DATA_DIR, NUM_PERMS, "TTA-Test")
    test_preds = [int(np.argmax(s)) for s in test_scores]

    submission = pd.DataFrame({"id": test_df["id"], "answer": test_preds})
    sub_path = OUTPUT_DIR / "submission.csv"
    submission.to_csv(sub_path, index=False)
    print(f"\nSubmission saved to {sub_path}")
    print(f"Answer distribution:\n{submission['answer'].value_counts().sort_index()}")

    diff = sum(a != b for a, b in zip(test_preds, [int(np.argmax(s)) for s in val_scores[:len(test_preds)]]))
    diff_baseline = sum(a != b for a, b in zip(test_preds, baseline_preds[:len(test_preds)]))
    print(f"\nTTA differs from baseline on test: comparing predictions...")


if __name__ == "__main__":
    main()

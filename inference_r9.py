"""
Run 9: Higher permutation voting (24 perms) on Run 7's model.
No retraining - just inference with more permutations for better debiasing.
"""
import json
import random
import pandas as pd
from PIL import Image
from tqdm import tqdm
import torch
import numpy as np
from collections import Counter
from pathlib import Path

from transformers import AutoProcessor, AutoModelForVision2Seq, BitsAndBytesConfig
from peft import PeftModel

from config import *
from utils import build_chat_prompt

NUM_PERMS = 24
OUTPUT_DIR_R9 = Path("output_r9")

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
    print(f"Model on device: {device}")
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


def run_permutation_voting(model, processor, device, df, data_dir, n_perms, desc="PermVote"):
    preds = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=desc):
        image = Image.open(data_dir / row["image_path"]).convert("RGB")
        choices = row["choices"] if isinstance(row["choices"], list) else json.loads(row["choices"])
        num_c = len(choices)

        vote_scores = np.zeros(num_c)
        perms = generate_permutations(num_c, n_perms)
        for perm in perms:
            shuffled_choices = [choices[i] for i in perm]
            shuffled_row = dict(row)
            shuffled_row["choices"] = shuffled_choices

            prompt = build_chat_prompt(shuffled_row, processor, include_answer=False)
            scores = score_choices(model, processor, image, prompt, num_c, device)

            for shuffled_pos, orig_idx in enumerate(perm):
                vote_scores[orig_idx] += scores[shuffled_pos]

        preds.append(int(np.argmax(vote_scores)))

    return preds


def main():
    print("=" * 60)
    print(f"RUN 9: Permutation Voting with {NUM_PERMS} permutations")
    print(f"Using Run 7 model (no retraining)")
    print("=" * 60)

    adapter_path = CHECKPOINT_DIR / "final_adapter"
    model, processor, device = load_model(str(adapter_path))

    # Val first to compare
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    val_df["choices"] = val_df["choices"].apply(json.loads)
    print(f"\nVal: {len(val_df)} samples, Permutations: {NUM_PERMS}")

    val_preds = run_permutation_voting(model, processor, device, val_df, DATA_DIR, NUM_PERMS, "Val")
    truths = val_df["answer"].astype(int).tolist()
    correct = sum(p == t for p, t in zip(val_preds, truths))
    acc = correct / len(truths)
    print(f"\nVal accuracy ({NUM_PERMS} perms): {acc:.4f} ({correct}/{len(truths)})")
    print(f"  (Run 7 with 8 perms: 0.7424 (778/1048))")
    dist = Counter(val_preds)
    print(f"  Distribution: {dict(sorted(dist.items()))}")

    # Test
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_df["choices"] = test_df["choices"].apply(json.loads)
    print(f"\nTest: {len(test_df)} samples, Permutations: {NUM_PERMS}")

    test_preds = run_permutation_voting(model, processor, device, test_df, DATA_DIR, NUM_PERMS, "Test")

    OUTPUT_DIR_R9.mkdir(parents=True, exist_ok=True)
    submission = pd.DataFrame({"id": test_df["id"], "answer": test_preds})
    sub_path = OUTPUT_DIR_R9 / "submission.csv"
    submission.to_csv(sub_path, index=False)
    print(f"\nSubmission saved to {sub_path}")
    print(submission.head(10))
    print(f"\nAnswer distribution:")
    print(submission["answer"].value_counts().sort_index())


if __name__ == "__main__":
    main()

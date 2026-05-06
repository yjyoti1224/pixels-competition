"""
Logit Ensemble: Average log-probabilities from R7 and R8b models.
More powerful than majority vote because it uses confidence information.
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

NUM_PERMS = 8
OUTPUT_DIR = Path("output_ensemble_logit")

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


def get_scores_permvote(model, processor, device, df, data_dir, n_perms, desc="Scores"):
    """Return per-question score arrays (not predictions)."""
    all_scores = []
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

        all_scores.append(vote_scores)

    return all_scores


def unload_model(model, processor):
    """Free GPU memory."""
    del model
    del processor
    torch.cuda.empty_cache()
    import gc
    gc.collect()


def main():
    print("=" * 60)
    print("LOGIT ENSEMBLE: R7 + R8b score-level averaging")
    print(f"Permutations per model: {NUM_PERMS}")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    val_df["choices"] = val_df["choices"].apply(json.loads)
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_df["choices"] = test_df["choices"].apply(json.loads)

    # --- Model 1: Run 7 ---
    print("\n>>> Loading Run 7 model <<<")
    adapter_r7 = CHECKPOINT_DIR / "final_adapter"
    model, processor, device = load_model(str(adapter_r7))

    print(f"\nR7 Val scores ({len(val_df)} samples)...")
    val_scores_r7 = get_scores_permvote(model, processor, device, val_df, DATA_DIR, NUM_PERMS, "R7-Val")

    print(f"\nR7 Test scores ({len(test_df)} samples)...")
    test_scores_r7 = get_scores_permvote(model, processor, device, test_df, DATA_DIR, NUM_PERMS, "R7-Test")

    # R7 standalone accuracy
    val_preds_r7 = [int(np.argmax(s)) for s in val_scores_r7]
    truths = val_df["answer"].astype(int).tolist()
    acc_r7 = sum(p == t for p, t in zip(val_preds_r7, truths)) / len(truths)
    print(f"\nR7 val accuracy: {acc_r7:.4f}")

    print("\nUnloading R7 model...")
    unload_model(model, processor)

    # --- Model 2: Run 8b ---
    print("\n>>> Loading Run 8b model <<<")
    adapter_r8b = Path("checkpoints_r8b") / "final_adapter"
    model, processor, device = load_model(str(adapter_r8b))

    print(f"\nR8b Val scores ({len(val_df)} samples)...")
    val_scores_r8b = get_scores_permvote(model, processor, device, val_df, DATA_DIR, NUM_PERMS, "R8b-Val")

    print(f"\nR8b Test scores ({len(test_df)} samples)...")
    test_scores_r8b = get_scores_permvote(model, processor, device, test_df, DATA_DIR, NUM_PERMS, "R8b-Test")

    # R8b standalone accuracy
    val_preds_r8b = [int(np.argmax(s)) for s in val_scores_r8b]
    acc_r8b = sum(p == t for p, t in zip(val_preds_r8b, truths)) / len(truths)
    print(f"\nR8b val accuracy: {acc_r8b:.4f}")

    print("\nUnloading R8b model...")
    unload_model(model, processor)

    # --- Ensemble: weighted average of scores ---
    # Try multiple weight combinations
    best_acc = 0
    best_w = None
    for w_r7 in [0.5, 0.6, 0.7, 0.75, 0.8]:
        w_r8b = 1.0 - w_r7
        val_preds = []
        for s7, s8b in zip(val_scores_r7, val_scores_r8b):
            combined = w_r7 * s7 + w_r8b * s8b
            val_preds.append(int(np.argmax(combined)))
        acc = sum(p == t for p, t in zip(val_preds, truths)) / len(truths)
        print(f"\nWeights R7={w_r7:.2f}, R8b={w_r8b:.2f} => Val acc: {acc:.4f} ({sum(p == t for p, t in zip(val_preds, truths))}/{len(truths)})")
        if acc > best_acc:
            best_acc = acc
            best_w = w_r7

    print(f"\n*** Best weights: R7={best_w:.2f}, R8b={1-best_w:.2f} => Val acc: {best_acc:.4f} ***")

    # Generate test submission with best weights
    test_preds = []
    for s7, s8b in zip(test_scores_r7, test_scores_r8b):
        combined = best_w * s7 + (1 - best_w) * s8b
        test_preds.append(int(np.argmax(combined)))

    # Also save equal-weight version
    test_preds_equal = []
    for s7, s8b in zip(test_scores_r7, test_scores_r8b):
        combined = 0.5 * s7 + 0.5 * s8b
        test_preds_equal.append(int(np.argmax(combined)))

    # Save best-weight submission
    submission = pd.DataFrame({"id": test_df["id"], "answer": test_preds})
    sub_path = OUTPUT_DIR / "submission_best.csv"
    submission.to_csv(sub_path, index=False)
    print(f"\nBest-weight submission saved to {sub_path}")
    print(f"Answer distribution:\n{submission['answer'].value_counts().sort_index()}")

    # Save equal-weight submission
    submission_eq = pd.DataFrame({"id": test_df["id"], "answer": test_preds_equal})
    sub_eq_path = OUTPUT_DIR / "submission_equal.csv"
    submission_eq.to_csv(sub_eq_path, index=False)
    print(f"\nEqual-weight submission saved to {sub_eq_path}")

    # Compare with R7
    diff_best = sum(a != b for a, b in zip(test_preds, [int(np.argmax(s)) for s in test_scores_r7]))
    diff_equal = sum(a != b for a, b in zip(test_preds_equal, [int(np.argmax(s)) for s in test_scores_r7]))
    print(f"\nBest-weight differs from R7 on {diff_best} test questions")
    print(f"Equal-weight differs from R7 on {diff_equal} test questions")


if __name__ == "__main__":
    main()

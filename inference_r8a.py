"""
Inference for Run 8a: permutation voting with metadata prompts.
Strategies:
  A) Log-likelihood (baseline)
  B) Permutation voting
  C) Ensemble + permutation voting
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

from config_r8a import *
from utils import compute_accuracy


random.seed(SEED)
np.random.seed(SEED)


def build_meta_prompt(row, processor, include_answer=False):
    """Build prompt with subject/grade/topic metadata."""
    context_parts = []

    meta_parts = []
    for field in ["subject", "topic", "category", "skill"]:
        val = row.get(field, "")
        if pd.notna(val) and str(val).strip():
            meta_parts.append(f"{field.capitalize()}: {str(val).strip()}")
    grade = row.get("grade", "")
    if pd.notna(grade) and str(grade).strip():
        meta_parts.append(f"Grade: {str(grade).strip()}")

    if meta_parts:
        context_parts.append("\n".join(meta_parts))

    lecture = row.get("lecture", "")
    hint = row.get("hint", "")
    if pd.notna(lecture) and str(lecture).strip():
        context_parts.append(str(lecture).strip())
    if pd.notna(hint) and str(hint).strip():
        context_parts.append(str(hint).strip())

    choices = row["choices"]
    if isinstance(choices, str):
        choices = json.loads(choices)
    choices_str = "\n".join(f"{CHOICE_LETTERS[i]}. {c}" for i, c in enumerate(choices))

    question_text = ""
    if context_parts:
        question_text += "Context:\n" + "\n".join(context_parts) + "\n\n"
    question_text += f"Question: {row['question']}\n"
    question_text += f"Choices:\n{choices_str}\n"
    question_text += "Answer with just the letter."

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": question_text},
            ],
        }
    ]

    if include_answer:
        answer_idx = int(row["answer"])
        messages.append({
            "role": "assistant",
            "content": [{"type": "text", "text": CHOICE_LETTERS[answer_idx]}],
        })

    text = processor.apply_chat_template(
        messages, tokenize=False,
        add_generation_prompt=not include_answer,
    )
    return text


def load_model(adapter_path=None):
    """Load base model + optional LoRA adapter."""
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
    if adapter_path:
        print(f"Loading adapter: {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    device = next(model.parameters()).device
    print(f"Model on device: {device}")
    return model, processor, device


def score_choices(model, processor, image, prompt_text, num_choices, device):
    """Score each answer letter by log-probability at last position."""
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
    """Generate N random permutations of choice indices."""
    indices = list(range(num_choices))
    perms = [indices[:]]
    seen = {tuple(indices)}
    for _ in range(n_perms * 3):
        if len(perms) >= n_perms:
            break
        perm = indices[:]
        random.shuffle(perm)
        t = tuple(perm)
        if t not in seen:
            seen.add(t)
            perms.append(perm)
    return perms


def run_loglik(model, processor, device, df, data_dir, desc="LL"):
    """Log-likelihood scoring."""
    preds, all_scores = [], []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=desc):
        image = Image.open(data_dir / row["image_path"]).convert("RGB")
        choices = row["choices"] if isinstance(row["choices"], list) else json.loads(row["choices"])
        prompt = build_meta_prompt(row, processor, include_answer=False)
        scores = score_choices(model, processor, image, prompt, len(choices), device)
        preds.append(int(np.argmax(scores)))
        all_scores.append(scores)
    return preds, all_scores


def run_permutation_voting(model, processor, device, df, data_dir, n_perms=NUM_PERMUTATIONS, desc="PermVote"):
    """Permutation voting: shuffle choices, score, map back, majority vote."""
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

            prompt = build_meta_prompt(shuffled_row, processor, include_answer=False)
            scores = score_choices(model, processor, image, prompt, num_c, device)

            for shuffled_pos, orig_idx in enumerate(perm):
                vote_scores[orig_idx] += scores[shuffled_pos]

        preds.append(int(np.argmax(vote_scores)))

    return preds


def find_checkpoints():
    """Find all available checkpoint directories."""
    ckpts = []
    final = CHECKPOINT_DIR / "final_adapter"
    if final.exists():
        ckpts.append(str(final))
    for p in sorted(CHECKPOINT_DIR.glob("checkpoint-*")):
        if (p / "adapter_model.safetensors").exists() or (p / "adapter_model.bin").exists():
            ckpts.append(str(p))
    return ckpts


def run_ensemble_permvote(processor, device, df, data_dir, checkpoints, n_perms=NUM_PERMUTATIONS):
    """Checkpoint ensemble + permutation voting."""
    n_samples = len(df)
    max_choices = df["choices"].apply(lambda c: len(c) if isinstance(c, list) else len(json.loads(c))).max()
    combined_scores = np.zeros((n_samples, max_choices))

    for ckpt_path in checkpoints:
        print(f"\n  Loading checkpoint: {ckpt_path}")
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
        model = PeftModel.from_pretrained(model, ckpt_path)
        model.eval()

        for i, (_, row) in enumerate(tqdm(df.iterrows(), total=len(df), desc=f"Ckpt-{Path(ckpt_path).name}")):
            image = Image.open(data_dir / row["image_path"]).convert("RGB")
            choices = row["choices"] if isinstance(row["choices"], list) else json.loads(row["choices"])
            num_c = len(choices)

            perms = generate_permutations(num_c, n_perms)
            for perm in perms:
                shuffled_choices = [choices[j] for j in perm]
                shuffled_row = dict(row)
                shuffled_row["choices"] = shuffled_choices

                prompt = build_meta_prompt(shuffled_row, processor, include_answer=False)
                scores = score_choices(model, processor, image, prompt, num_c, device)

                for shuffled_pos, orig_idx in enumerate(perm):
                    combined_scores[i, orig_idx] += scores[shuffled_pos]

        del model
        torch.cuda.empty_cache()

    preds = [int(np.argmax(combined_scores[i])) for i in range(n_samples)]
    return preds


def print_results(preds, df, name):
    acc = None
    if "answer" in df.columns:
        truths = df["answer"].astype(int).tolist()
        acc = compute_accuracy(preds, truths)
        correct = sum(p == t for p, t in zip(preds, truths))
        print(f"  {name}: {acc:.4f} ({correct}/{len(truths)})")
    dist = Counter(preds)
    print(f"  Distribution: {dict(sorted(dist.items()))}")
    return acc


def main():
    print("=" * 60)
    print("RUN 8a INFERENCE — LL + PermVote + Ensemble (with metadata)")
    print("=" * 60)

    adapter_path = CHECKPOINT_DIR / "final_adapter"
    model, processor, device = load_model(
        str(adapter_path) if adapter_path.exists() else None
    )

    val_df = pd.read_csv(DATA_DIR / "val.csv")
    val_df["choices"] = val_df["choices"].apply(json.loads)
    print(f"Val: {len(val_df)} samples\n")

    results = {}

    # ── A: Standard log-likelihood ──
    print("── Strategy A: Log-likelihood ──")
    preds_a, _ = run_loglik(model, processor, device, val_df, DATA_DIR, "LL")
    results["A_loglik"] = print_results(preds_a, val_df, "Log-likelihood")

    # ── B: Permutation voting ──
    print(f"\n── Strategy B: Permutation voting ({NUM_PERMUTATIONS} perms) ──")
    preds_b = run_permutation_voting(model, processor, device, val_df, DATA_DIR, NUM_PERMUTATIONS, "PermVote")
    results["B_permvote"] = print_results(preds_b, val_df, "Permutation voting")

    del model
    torch.cuda.empty_cache()

    # ── C: Ensemble + permutation voting ──
    checkpoints = find_checkpoints()
    if len(checkpoints) > 1:
        print(f"\n── Strategy C: Ensemble + PermVote ({len(checkpoints)} ckpts x {NUM_PERMUTATIONS} perms) ──")
        preds_c = run_ensemble_permvote(processor, device, val_df, DATA_DIR, checkpoints, NUM_PERMUTATIONS)
        results["C_ens_permvote"] = print_results(preds_c, val_df, "Ensemble+PermVote")
    else:
        print(f"\n── Strategy C: Skipped (only {len(checkpoints)} checkpoint) ──")

    # ── Summary ──
    print(f"\n{'=' * 60}")
    print("RESULTS SUMMARY")
    for name in sorted(results, key=lambda k: results[k] or 0, reverse=True):
        print(f"  {name}: {results[name]:.4f}")

    best = max(results, key=lambda k: results[k] or 0)
    print(f"\nBEST -> {best}: {results[best]:.4f}")
    print(f"{'=' * 60}")

    # ── Run best on test ──
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_df["choices"] = test_df["choices"].apply(json.loads)
    print(f"\nRunning best strategy on {len(test_df)} test samples...")

    if best == "A_loglik":
        model, processor, device = load_model(str(adapter_path))
        test_preds, _ = run_loglik(model, processor, device, test_df, DATA_DIR, "Test")
    elif best == "B_permvote":
        model, processor, device = load_model(str(adapter_path))
        test_preds = run_permutation_voting(model, processor, device, test_df, DATA_DIR, NUM_PERMUTATIONS, "Test")
    elif best == "C_ens_permvote":
        test_preds = run_ensemble_permvote(processor, device, test_df, DATA_DIR, checkpoints, NUM_PERMUTATIONS, "Test")

    submission = pd.DataFrame({"id": test_df["id"], "answer": test_preds})
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sub_path = OUTPUT_DIR / "submission.csv"
    submission.to_csv(sub_path, index=False)
    print(f"\nSubmission saved to {sub_path}")
    print(submission.head(10))
    print(f"\nAnswer distribution:")
    print(submission["answer"].value_counts().sort_index())


if __name__ == "__main__":
    main()

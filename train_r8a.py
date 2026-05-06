"""
QLoRA fine-tuning of SmolVLM-500M-Instruct for science MCQ.
Run 8a: Unfreeze projector + metadata prompt + option shuffling + MLP LoRA.
"""
import os
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset

from transformers import (
    AutoProcessor,
    AutoModelForVision2Seq,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from config_r8a import *

# ── Reproducibility ──────────────────────────────────────────────────────
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


def build_meta_prompt(row, processor, include_answer=False):
    """Build prompt with subject/grade/topic metadata for richer context."""
    context_parts = []

    # Add metadata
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

    # Add hint and lecture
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


# ── Dataset ──────────────────────────────────────────────────────────────
class ScienceQADataset(Dataset):
    def __init__(self, df, data_dir, processor):
        self.df = df.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.processor = processor

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(self.data_dir / row["image_path"]).convert("RGB")

        # Shuffle choices to remove position bias
        choices = row["choices"] if isinstance(row["choices"], list) else json.loads(row["choices"])
        answer_idx = int(row["answer"])
        indices = list(range(len(choices)))
        random.shuffle(indices)
        shuffled_choices = [choices[i] for i in indices]
        new_answer = indices.index(answer_idx)

        shuffled_row = dict(row)
        shuffled_row["choices"] = shuffled_choices
        shuffled_row["answer"] = new_answer

        text_with_answer = build_meta_prompt(shuffled_row, self.processor, include_answer=True)
        text_no_answer = build_meta_prompt(shuffled_row, self.processor, include_answer=False)

        full_enc = self.processor(
            text=[text_with_answer], images=[image], return_tensors="pt",
        )
        prompt_enc = self.processor(
            text=[text_no_answer], images=[image], return_tensors="pt",
        )

        input_ids = full_enc["input_ids"].squeeze(0)
        attention_mask = full_enc["attention_mask"].squeeze(0)
        pixel_values = full_enc["pixel_values"].squeeze(0)

        labels = input_ids.clone()
        prompt_len = prompt_enc["input_ids"].shape[1]
        labels[:prompt_len] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "labels": labels,
        }


# ── Dynamic collate ──────────────────────────────────────────────────────
def make_collate_fn(pad_token_id):
    def collate_fn(batch):
        max_len = max(x["input_ids"].shape[0] for x in batch)
        padded_ids, padded_attn, padded_labels = [], [], []

        for x in batch:
            pad_len = max_len - x["input_ids"].shape[0]
            padded_ids.append(torch.cat([x["input_ids"], torch.full((pad_len,), pad_token_id)]))
            padded_attn.append(torch.cat([x["attention_mask"], torch.zeros(pad_len, dtype=torch.long)]))
            padded_labels.append(torch.cat([x["labels"], torch.full((pad_len,), -100)]))

        max_tiles = max(x["pixel_values"].shape[0] for x in batch)
        padded_pixels, pixel_masks = [], []

        for x in batch:
            pv = x["pixel_values"]
            n_tiles = pv.shape[0]
            if n_tiles < max_tiles:
                pad = torch.zeros(max_tiles - n_tiles, *pv.shape[1:], dtype=pv.dtype)
                pv = torch.cat([pv, pad], dim=0)
            padded_pixels.append(pv)
            mask = torch.zeros(max_tiles, pv.shape[2], pv.shape[3], dtype=torch.bool)
            mask[:n_tiles] = True
            pixel_masks.append(mask)

        return {
            "input_ids": torch.stack(padded_ids),
            "attention_mask": torch.stack(padded_attn),
            "pixel_values": torch.stack(padded_pixels),
            "pixel_attention_mask": torch.stack(pixel_masks),
            "labels": torch.stack(padded_labels),
        }
    return collate_fn


def main():
    print("=" * 60)
    print("PIXELS TO PREDICTIONS — Run 8a (Projector + Metadata + Shuffle)")
    print("=" * 60)

    # ── Load data ────────────────────────────────────────────────────────
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    for df in [train_df, val_df]:
        df["choices"] = df["choices"].apply(json.loads)

    print(f"Train: {len(train_df)}, Val: {len(val_df)}")

    # ── Load processor ───────────────────────────────────────────────────
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    # ── QLoRA model ──────────────────────────────────────────────────────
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
    model = prepare_model_for_kbit_training(model)

    # ── Unfreeze vision-language projector ────────────────────────────────
    projector_params = 0
    if UNFREEZE_PROJECTOR:
        for name, param in model.named_parameters():
            if "connector" in name or "multi_modal_projector" in name:
                if param.dtype in (torch.float16, torch.float32, torch.bfloat16):
                    param.requires_grad = True
                    projector_params += param.numel()
        print(f"Unfroze projector: {projector_params:,} params")

    # ── Apply LoRA ───────────────────────────────────────────────────────
    lora_config = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} ({trainable/total*100:.2f}%)")
    print(f"Trainable: {trainable/1e6:.2f}M (limit: 5.00M)")
    print(f"  LoRA: {(trainable - projector_params)/1e6:.2f}M + Projector: {projector_params/1e6:.2f}M")
    assert trainable <= 5_000_000, f"OVER LIMIT: {trainable:,} > 5,000,000"

    # ── Datasets ─────────────────────────────────────────────────────────
    train_dataset = ScienceQADataset(train_df, DATA_DIR, processor)
    val_dataset = ScienceQADataset(val_df, DATA_DIR, processor)

    sample = train_dataset[0]
    print(f"\nSanity check:")
    print(f"  input_ids: {sample['input_ids'].shape}")
    print(f"  pixel_values: {sample['pixel_values'].shape}")
    n_answer = (sample['labels'] != -100).sum().item()
    print(f"  answer tokens: {n_answer}")
    non_masked = sample["labels"][sample["labels"] != -100]
    decoded = processor.tokenizer.decode(non_masked)
    print(f"  answer text: \"{decoded}\"")

    # ── Training ─────────────────────────────────────────────────────────
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(CHECKPOINT_DIR),
        num_train_epochs=NUM_TRAIN_EPOCHS,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type=LR_SCHEDULER,
        max_grad_norm=MAX_GRAD_NORM,
        fp16=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=EVAL_STEPS,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=SEED,
        dataloader_num_workers=4,
        remove_unused_columns=False,
        gradient_checkpointing=True,
    )

    collate_fn = make_collate_fn(processor.tokenizer.pad_token_id)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collate_fn,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE)],
    )

    print(f"\nTraining: {NUM_TRAIN_EPOCHS} epochs, {len(train_dataset)} samples")
    print(f"Effective batch: {PER_DEVICE_TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")
    train_result = trainer.train()

    print(f"\nTraining complete!")
    print(f"  Train loss: {train_result.training_loss:.4f}")
    print(f"  Runtime: {train_result.metrics['train_runtime']:.0f}s")

    # ── Save adapter ─────────────────────────────────────────────────────
    adapter_path = CHECKPOINT_DIR / "final_adapter"
    model.save_pretrained(str(adapter_path))
    processor.save_pretrained(str(adapter_path))
    print(f"Adapter saved to {adapter_path}")

    eval_results = trainer.evaluate()
    print(f"Val loss: {eval_results['eval_loss']:.4f}")


if __name__ == "__main__":
    main()

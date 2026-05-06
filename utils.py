"""
Utility functions: prompt building, log-likelihood scoring, helpers.
"""
import re
import json
import torch
import pandas as pd
from config import CHOICE_LETTERS


def build_prompt(row, include_answer=False):
    """Build text prompt for SmolVLM. <image> token = where model attends to image."""
    context_parts = []
    lecture = row.get("lecture", "")
    hint = row.get("hint", "")
    if pd.notna(lecture) and str(lecture).strip():
        context_parts.append(str(lecture).strip())
    if pd.notna(hint) and str(hint).strip():
        context_parts.append(str(hint).strip())
    context_str = "\n".join(context_parts)

    choices = row["choices"]
    if isinstance(choices, str):
        choices = json.loads(choices)
    choices_str = "\n".join(
        f"  {CHOICE_LETTERS[i]}. {c}" for i, c in enumerate(choices)
    )

    prompt = "<image>\n"
    if context_str:
        prompt += f"Context:\n{context_str}\n\n"
    prompt += f"Question: {row['question']}\n"
    prompt += f"Choices:\n{choices_str}\n"
    prompt += "Answer:"

    if include_answer:
        answer_idx = int(row["answer"])
        prompt += f" {CHOICE_LETTERS[answer_idx]}"

    return prompt


def build_chat_prompt(row, processor, include_answer=False):
    """Build prompt using SmolVLM's native chat template for better alignment."""
    context_parts = []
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


def build_cot_prompt(row, processor, include_answer=False):
    """Build Chain-of-Thought prompt with solution reasoning."""
    context_parts = []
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
    question_text += "Explain your reasoning step by step, then state the answer letter."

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
        answer_letter = CHOICE_LETTERS[answer_idx]

        solution = row.get("solution", "")
        if pd.notna(solution) and str(solution).strip():
            assistant_text = f"{str(solution).strip()}\n\nThe answer is {answer_letter}."
        else:
            assistant_text = f"The answer is {answer_letter}."

        messages.append({
            "role": "assistant",
            "content": [{"type": "text", "text": assistant_text}],
        })

    text = processor.apply_chat_template(
        messages, tokenize=False,
        add_generation_prompt=not include_answer,
    )
    return text


def parse_answer_from_text(text, num_choices):
    """Parse answer letter from generated text. Returns 0-indexed choice."""
    text_upper = text.strip().upper()
    valid_letters = CHOICE_LETTERS[:num_choices]

    # Pattern 1: "The answer is X"
    match = re.search(r'THE ANSWER IS\s*([A-Z])', text_upper)
    if match and match.group(1) in valid_letters:
        return CHOICE_LETTERS.index(match.group(1))

    # Pattern 2: "Answer: X"
    match = re.search(r'ANSWER[:\s]+([A-Z])', text_upper)
    if match and match.group(1) in valid_letters:
        return CHOICE_LETTERS.index(match.group(1))

    # Pattern 3: Last standalone valid letter in the text
    for match in reversed(list(re.finditer(r'\b([A-Z])\b', text_upper))):
        letter = match.group(1)
        if letter in valid_letters:
            return CHOICE_LETTERS.index(letter)

    return 0  # default to A


def score_choices_loglikelihood(model, processor, image, prompt_text, num_choices, device):
    """Score each answer choice by log-probability at the last token position."""
    choice_tokens = []
    for i in range(num_choices):
        letter = CHOICE_LETTERS[i]
        token_ids = processor.tokenizer.encode(f" {letter}", add_special_tokens=False)
        choice_tokens.append(token_ids[-1])

    inputs = processor(text=[prompt_text], images=[image], return_tensors="pt")
    inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}

    with torch.inference_mode():
        logits = model(**inputs).logits[0, -1, :]
        log_probs = torch.log_softmax(logits, dim=-1)
        choice_log_probs = [log_probs[tid].item() for tid in choice_tokens]

    predicted_idx = max(range(num_choices), key=lambda i: choice_log_probs[i])
    return predicted_idx, choice_log_probs


def compute_accuracy(predictions, ground_truth):
    """Compute classification accuracy."""
    correct = sum(p == g for p, g in zip(predictions, ground_truth))
    return correct / len(predictions) if predictions else 0.0

"""Quick test: base model (no fine-tuning) on 200 val samples."""
import json, torch, pandas as pd
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForVision2Seq, BitsAndBytesConfig
from config import *
from utils import build_chat_prompt, compute_accuracy

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
model = AutoModelForVision2Seq.from_pretrained(MODEL_ID, quantization_config=bnb, device_map='auto')
processor = AutoProcessor.from_pretrained(MODEL_ID)
model.eval()
device = next(model.parameters()).device
print(f"Device: {device}")

val_df = pd.read_csv(DATA_DIR / 'val.csv')
val_df['choices'] = val_df['choices'].apply(json.loads)
df = val_df.head(200)

preds = []
for _, row in tqdm(df.iterrows(), total=len(df), desc="Base model"):
    image = Image.open(DATA_DIR / row['image_path']).convert('RGB')
    choices = row['choices']
    prompt = build_chat_prompt(row, processor, include_answer=False)
    toks = [processor.tokenizer.encode(f' {CHOICE_LETTERS[i]}', add_special_tokens=False)[-1] for i in range(len(choices))]
    inp = processor(text=[prompt], images=[image], return_tensors='pt')
    inp = {k: v.to(device) for k, v in inp.items() if torch.is_tensor(v)}
    with torch.inference_mode():
        logits = model(**inp).logits[0, -1, :]
        lp = torch.log_softmax(logits, dim=-1)
    preds.append(int(max(range(len(choices)), key=lambda i: lp[toks[i]].item())))

truths = df['answer'].astype(int).tolist()
acc = sum(p == t for p, t in zip(preds, truths)) / len(truths)
correct = sum(p == t for p, t in zip(preds, truths))
print(f"BASE MODEL (no fine-tuning): {acc:.4f} ({correct}/{len(truths)})")
from collections import Counter
print(f"Distribution: {dict(sorted(Counter(preds).items()))}")

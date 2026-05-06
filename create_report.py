"""Generate project report as DOCX."""
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

doc = Document()

# ── Styles ────────────────────────────────────────────────────────
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)
style.paragraph_format.space_after = Pt(6)
style.paragraph_format.line_spacing = 1.15

for level in range(1, 4):
    h = doc.styles[f"Heading {level}"]
    h.font.color.rgb = RGBColor(0, 51, 102)

# ── Title ─────────────────────────────────────────────────────────
title = doc.add_heading("Pixels to Predictions: DL Vision Challenge", level=0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER

subtitle = doc.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = subtitle.add_run("Project Report — Deep Learning (Spring 2026)")
run.font.size = Pt(13)
run.font.color.rgb = RGBColor(80, 80, 80)

info = doc.add_paragraph()
info.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = info.add_run("Jyoti Yadav\nNYU Tandon School of Engineering\nApril 2026")
run.font.size = Pt(11)
run.font.color.rgb = RGBColor(100, 100, 100)

doc.add_paragraph("")

# ══════════════════════════════════════════════════════════════════
# 1. INTRODUCTION
# ══════════════════════════════════════════════════════════════════
doc.add_heading("1. Introduction", level=1)

doc.add_paragraph(
    "This report documents my approach to the Kaggle competition "
    "\"Pixels to Predictions: DL Vision Challenge,\" which is the final assessment "
    "for the Deep Learning course (Spring 2026). The task is to fine-tune a "
    "Vision-Language Model (VLM) to answer science multiple-choice questions "
    "that require interpreting visual diagrams alongside textual context."
)

doc.add_heading("1.1 Task Description", level=2)
doc.add_paragraph(
    "Given a scientific image (diagram, chart, map, etc.), a textual question, "
    "optional context (lecture notes, hints), and a set of answer choices, "
    "the model must select the correct answer. The evaluation metric is classification accuracy."
)

doc.add_heading("1.2 Constraints", level=2)
bullets = [
    "Model: HuggingFaceTB/SmolVLM-500M-Instruct (~500M parameters)",
    "Maximum trainable parameters: 5,000,000",
    "Hardware target: Colab/Kaggle free tier (T4 GPU, 16GB VRAM)",
    "Fine-tuning method: QLoRA (4-bit quantization + LoRA adapters)",
]
for b in bullets:
    doc.add_paragraph(b, style="List Bullet")

# ══════════════════════════════════════════════════════════════════
# 2. DATASET
# ══════════════════════════════════════════════════════════════════
doc.add_heading("2. Dataset Overview", level=1)

doc.add_paragraph(
    "The dataset is derived from ScienceQA and contains science MCQs across "
    "natural science, social science, and language science, spanning grades 1-12. "
    "Each sample includes an image, a question, answer choices (2-5 options), "
    "and optional lecture/hint context."
)

# Dataset split table
table = doc.add_table(rows=4, cols=3)
table.style = "Light Grid Accent 1"
table.alignment = WD_TABLE_ALIGNMENT.CENTER
headers = ["Split", "Samples", "Purpose"]
for i, h in enumerate(headers):
    table.rows[0].cells[i].text = h
data = [
    ("Train", "3,109", "Fine-tuning the model"),
    ("Validation", "1,048", "Hyperparameter tuning and early stopping"),
    ("Test", "1,008", "Final predictions for Kaggle submission"),
]
for r, (a, b, c) in enumerate(data, 1):
    table.rows[r].cells[0].text = a
    table.rows[r].cells[1].text = b
    table.rows[r].cells[2].text = c

doc.add_paragraph("")

doc.add_heading("2.1 Data Characteristics", level=2)
doc.add_paragraph(
    "Subject distribution: Natural science dominates (73%), followed by social science (25%) "
    "and language science (2%). Grade levels range from grade 1 to grade 12, with the majority "
    "in grades 4-8. The number of answer choices varies: 3-choice questions are most common (50%), "
    "followed by 4-choice (25%), 2-choice (21%), and 5-choice (4%). "
    "The answer distribution is somewhat imbalanced, with answers A and B being more frequent."
)

# ══════════════════════════════════════════════════════════════════
# 3. STARTER NOTEBOOK
# ══════════════════════════════════════════════════════════════════
doc.add_heading("3. Starter Notebook Analysis", level=1)

doc.add_paragraph(
    "The course provided a starter notebook with the following components:"
)

doc.add_heading("3.1 What Was Provided", level=2)
items = [
    ("Data loading", "CSV parsing, JSON choice decoding, and a basic PyTorch Dataset class "
     "that resizes images to 224x224 and builds text prompts with an <image> token."),
    ("Prompt format", "A build_prompt() function that constructs: <image> + Context (lecture/hint) "
     "+ Question + Choices (A/B/C/D) + Answer. The answer letter is appended during training."),
    ("Model loading", "Loads SmolVLM-500M-Instruct with AutoModelForVision2Seq and AutoProcessor. "
     "Demonstrates a single inference example using greedy generation."),
    ("Inference demo", "One validation sample processed through the base model. The base model "
     "produced verbose, inconsistent output — repeating the prompt and giving contradictory "
     "answers (both B and A for the same question)."),
]
for title_text, desc in items:
    p = doc.add_paragraph()
    run = p.add_run(f"{title_text}: ")
    run.bold = True
    p.add_run(desc)

doc.add_heading("3.2 What Was NOT Provided (My Contributions)", level=2)
items = [
    "QLoRA fine-tuning pipeline (quantization config, LoRA adapter setup, training loop)",
    "Log-likelihood scoring for MCQ inference (scoring P(A), P(B), etc. instead of free-form generation)",
    "Dynamic collation for variable-length text and variable-size pixel values",
    "Loss masking to train only on answer tokens",
    "Early stopping and regularization strategies",
    "Chat template prompt format aligned with SmolVLM's pre-training",
    "HPC deployment scripts (SLURM, environment setup, deployment automation)",
    "Iterative debugging and optimization across multiple runs",
]
for item in items:
    doc.add_paragraph(item, style="List Bullet")

# ══════════════════════════════════════════════════════════════════
# 4. MY APPROACH
# ══════════════════════════════════════════════════════════════════
doc.add_heading("4. My Approach", level=1)

doc.add_heading("4.1 Architecture: QLoRA Fine-Tuning", level=2)
doc.add_paragraph(
    "I used QLoRA (Quantized Low-Rank Adaptation) to fine-tune SmolVLM-500M-Instruct "
    "within the 5M trainable parameter constraint. The base model weights are frozen and "
    "quantized to 4-bit NF4 format using bitsandbytes, while small trainable LoRA adapter "
    "matrices are injected into the attention layers."
)

# LoRA config table
doc.add_heading("4.2 LoRA Configuration", level=2)
table = doc.add_table(rows=6, cols=2)
table.style = "Light Grid Accent 1"
table.alignment = WD_TABLE_ALIGNMENT.CENTER
table.rows[0].cells[0].text = "Parameter"
table.rows[0].cells[1].text = "Value"
lora_data = [
    ("LoRA rank (r)", "16"),
    ("LoRA alpha", "32"),
    ("Target modules", "q_proj, k_proj, v_proj, o_proj"),
    ("Trainable parameters", "4,161,536 (4.16M)"),
    ("Total parameters", "305,991,872"),
]
for r, (k, v) in enumerate(lora_data, 1):
    table.rows[r].cells[0].text = k
    table.rows[r].cells[1].text = v

doc.add_paragraph("")

doc.add_heading("4.3 Inference Strategy: Log-Likelihood Scoring", level=2)
doc.add_paragraph(
    "Instead of using free-form text generation (which produced unreliable output from the "
    "base model), I implemented log-likelihood scoring. For each answer choice (A, B, C, D), "
    "I compute the log-probability of that token at the last position of the prompt. "
    "The choice with the highest log-probability is selected as the prediction. "
    "This is more reliable than parsing generated text because it directly compares "
    "the model's confidence across all options."
)

doc.add_heading("4.4 Loss Masking", level=2)
doc.add_paragraph(
    "During training, loss is computed only on the answer token. All prompt tokens "
    "(image tokens, context, question, choices) have their labels set to -100, "
    "which PyTorch's CrossEntropyLoss ignores. This focuses the model's learning "
    "on predicting the correct answer letter rather than reconstructing the entire prompt."
)

doc.add_heading("4.5 Dynamic Collation", level=2)
doc.add_paragraph(
    "SmolVLM processes images by splitting them into 512x512 tiles. Different images "
    "produce different numbers of tiles (e.g., 13 vs 17), and different questions produce "
    "different text lengths. A custom collate function dynamically pads both text sequences "
    "(input_ids, attention_mask, labels) and pixel values (along the tile dimension) "
    "per batch, with a pixel_attention_mask to distinguish real tiles from padding."
)

# ══════════════════════════════════════════════════════════════════
# 5. DEVELOPMENT PROCESS
# ══════════════════════════════════════════════════════════════════
doc.add_heading("5. Development Process", level=1)

doc.add_heading("5.1 Step 1: Small-Scale Validation on Google Colab", level=2)
doc.add_paragraph(
    "Before committing to a full training run, I validated the entire pipeline on Google Colab "
    "(T4 GPU, 16GB VRAM) using a debug mode with 100 training samples and 1 epoch. "
    "This step was critical for catching bugs early."
)

doc.add_heading("Bugs Discovered and Fixed on Colab:", level=3)

bugs = [
    ("torch.cuda.get_device_properties(0).total_mem AttributeError",
     "The starter code used .total_mem which doesn't exist in Colab's PyTorch version. "
     "Fixed by changing to .total_memory."),
    ("Image token mismatch ValueError",
     "Setting max_length=512 with truncation caused the <image> token expansion "
     "(1,088 tokens for SmolVLM's 512x512 tiles) to be truncated, creating a mismatch "
     "between expected and actual token counts. Fixed by removing all padding, truncation, "
     "and max_length from the processor calls — handled instead in the collate function."),
    ("pixel_values size mismatch RuntimeError",
     "Different images produce different numbers of tiles, so torch.stack() failed. "
     "Fixed by implementing dynamic padding for pixel_values along the tile dimension "
     "with an accompanying pixel_attention_mask."),
]
for title_text, desc in bugs:
    p = doc.add_paragraph()
    run = p.add_run(f"{title_text}: ")
    run.bold = True
    p.add_run(desc)

doc.add_paragraph("")
p = doc.add_paragraph()
run = p.add_run("Debug run results: ")
run.bold = True
p.add_run(
    "2.23M trainable params (initial config with only q_proj, v_proj), "
    "train loss 1.53, val loss 1.69, val accuracy 24% on 100 samples. "
    "This confirmed the pipeline worked end-to-end."
)

doc.add_heading("5.2 Step 2: Configuration Optimization", level=2)
doc.add_paragraph(
    "After validating the pipeline, I expanded the LoRA target modules from "
    "[q_proj, v_proj] to [q_proj, k_proj, v_proj, o_proj], increasing trainable "
    "parameters from 2.23M to 4.16M (still under the 5M limit). I also increased "
    "epochs to 5 and adjusted the learning rate to 1e-4. Full training on Colab's T4 "
    "was estimated at 12-13 hours — too long for the free tier with disconnect risk."
)

doc.add_heading("5.3 Step 3: HPC Deployment (NYU BigPurple)", level=2)
doc.add_paragraph(
    "To train efficiently, I deployed the project to NYU Langone's BigPurple HPC cluster. "
    "I set up a modular codebase (config.py, utils.py, train.py, inference.py) with "
    "SLURM batch scripts for job scheduling. The A100 80GB GPU provided significantly "
    "more memory and compute than Colab's T4."
)

doc.add_heading("HPC Setup Challenges:", level=3)
hpc_issues = [
    ("CUDA version mismatch", "BigPurple has CUDA 11.8, not 12.1. Fixed module loads accordingly."),
    ("flash-attn build failure", "CUDA version conflict prevented flash-attention installation. "
     "This was optional and not needed — the pipeline works without it."),
    ("Package installation path", "Packages installed to ~/.local/ (user site-packages) instead of "
     "the conda environment. Resolved by using the correct environment activation in SLURM scripts."),
    ("Missing image data", "Initial upload missed the images directory. Uploaded train/, val/, test/ "
     "image folders separately."),
]
for title_text, desc in hpc_issues:
    p = doc.add_paragraph()
    run = p.add_run(f"{title_text}: ")
    run.bold = True
    p.add_run(desc)

# ══════════════════════════════════════════════════════════════════
# 6. FIRST RUN RESULTS
# ══════════════════════════════════════════════════════════════════
doc.add_heading("6. Run 1: Initial Full Training", level=1)

doc.add_heading("6.1 Configuration", level=2)
table = doc.add_table(rows=11, cols=2)
table.style = "Light Grid Accent 1"
table.alignment = WD_TABLE_ALIGNMENT.CENTER
table.rows[0].cells[0].text = "Parameter"
table.rows[0].cells[1].text = "Value"
run1_config = [
    ("GPU", "NVIDIA A100 80GB PCIe"),
    ("Epochs", "5"),
    ("Learning rate", "1e-4"),
    ("LoRA dropout", "0.05"),
    ("Weight decay", "0.01"),
    ("Warmup ratio", "0.05"),
    ("Batch size (effective)", "16 (4 x 4 gradient accumulation)"),
    ("LR scheduler", "Cosine"),
    ("Prompt format", "Raw text with <image> token"),
    ("Early stopping", "None"),
]
for r, (k, v) in enumerate(run1_config, 1):
    table.rows[r].cells[0].text = k
    table.rows[r].cells[1].text = v

doc.add_paragraph("")

doc.add_heading("6.2 Training Curves", level=2)
table = doc.add_table(rows=6, cols=3)
table.style = "Light Grid Accent 1"
table.alignment = WD_TABLE_ALIGNMENT.CENTER
table.rows[0].cells[0].text = "Epoch"
table.rows[0].cells[1].text = "Train Loss (approx)"
table.rows[0].cells[2].text = "Val Loss"
epoch_data = [
    ("1", "~0.65", "0.7006"),
    ("2", "~0.38", "0.5921 (best)"),
    ("3", "~0.22", "0.7486"),
    ("4", "~0.15", "0.9655"),
    ("5", "~0.10", "1.0759"),
]
for r, (a, b, c) in enumerate(epoch_data, 1):
    table.rows[r].cells[0].text = a
    table.rows[r].cells[1].text = b
    table.rows[r].cells[2].text = c

doc.add_paragraph("")

doc.add_heading("6.3 Results", level=2)
results = [
    "Total training time: 11,125 seconds (~3.1 hours)",
    "Best validation loss: 0.5921 (epoch 2)",
    "Final train loss: 0.3385",
    "Validation accuracy (log-likelihood scoring): 70.61% (740/1,048)",
    "The trainer correctly loaded the best checkpoint (epoch 2) via load_best_model_at_end=True",
]
for item in results:
    doc.add_paragraph(item, style="List Bullet")

doc.add_heading("6.4 Overfitting Analysis", level=2)
doc.add_paragraph(
    "The training curves reveal severe overfitting after epoch 2. While train loss continued "
    "decreasing steadily (0.65 to 0.10), validation loss increased sharply after its minimum "
    "at epoch 2 (0.59 to 1.08). This indicates the model memorized training data rather than "
    "learning generalizable patterns. The gap between train loss (0.10) and val loss (1.08) "
    "at epoch 5 is a classic overfitting signature."
)

doc.add_paragraph(
    "The answer distribution in predictions was also skewed: answers 0 and 1 were overrepresented "
    "(336 and 342 respectively), while answers 3 and 4 were underrepresented (76 and 12). "
    "Although the training data itself has some class imbalance, this degree of skew suggested "
    "the model developed a bias toward certain answer positions."
)

# ══════════════════════════════════════════════════════════════════
# 7. IMPROVEMENTS FOR RUN 2
# ══════════════════════════════════════════════════════════════════
doc.add_heading("7. Run 2: Improved Training (In Progress)", level=1)

doc.add_paragraph(
    "Based on the overfitting analysis from Run 1, I made the following changes to improve "
    "generalization and model performance:"
)

doc.add_heading("7.1 Changes Made", level=2)

# Comparison table
table = doc.add_table(rows=8, cols=4)
table.style = "Light Grid Accent 1"
table.alignment = WD_TABLE_ALIGNMENT.CENTER
headers = ["Parameter", "Run 1", "Run 2", "Rationale"]
for i, h in enumerate(headers):
    table.rows[0].cells[i].text = h
    table.rows[0].cells[i].paragraphs[0].runs[0].bold = True if table.rows[0].cells[i].paragraphs[0].runs else False

changes = [
    ("Epochs", "5", "3", "Best was epoch 2; epochs 3-5 only overfit"),
    ("Learning rate", "1e-4", "5e-5", "Slower, more stable convergence"),
    ("LoRA dropout", "0.05", "0.1", "Stronger regularization to prevent overfitting"),
    ("Weight decay", "0.01", "0.05", "Additional regularization on weights"),
    ("Warmup ratio", "0.05", "0.1", "Gentler learning rate warmup"),
    ("Early stopping", "None", "Patience=1", "Stop training when val loss increases"),
    ("Prompt format", "Raw <image> text", "Chat template", "Matches SmolVLM's pre-training format"),
]
for r, (a, b, c, d) in enumerate(changes, 1):
    table.rows[r].cells[0].text = a
    table.rows[r].cells[1].text = b
    table.rows[r].cells[2].text = c
    table.rows[r].cells[3].text = d

doc.add_paragraph("")

doc.add_heading("7.2 Chat Template Prompt Format", level=2)
doc.add_paragraph(
    "The most significant change is switching from raw text prompts to SmolVLM's native "
    "chat template format using processor.apply_chat_template(). The raw format placed an "
    "<image> token directly in the text, which does not match how SmolVLM was pre-trained "
    "for instruction following. The chat template wraps messages in the model's expected "
    "user/assistant turn structure, which should improve the model's ability to understand "
    "the task and generate accurate answers."
)

doc.add_heading("7.3 Early Stopping", level=2)
doc.add_paragraph(
    "Added EarlyStoppingCallback from HuggingFace Transformers with patience=1. "
    "This monitors validation loss after each epoch and stops training if the loss "
    "does not improve for one consecutive evaluation. Combined with load_best_model_at_end=True, "
    "this ensures the final model is always the best-generalizing checkpoint, "
    "preventing wasted compute on epochs that only overfit."
)

doc.add_heading("7.4 Expected Improvements", level=2)
items = [
    "Reduced overfitting through stronger regularization (2x dropout, 5x weight decay)",
    "More stable training from lower learning rate and longer warmup",
    "Better prompt-model alignment from native chat template format",
    "Automatic stopping at optimal epoch, saving compute time",
    "Estimated training time: ~1.5-2 hours (vs 3.1 hours for Run 1)",
]
for item in items:
    doc.add_paragraph(item, style="List Bullet")

# ══════════════════════════════════════════════════════════════════
# 8. PROJECT STRUCTURE
# ══════════════════════════════════════════════════════════════════
doc.add_heading("8. Project Structure", level=1)

files = [
    ("config.py", "Centralized hyperparameters and paths"),
    ("utils.py", "Prompt building, log-likelihood scoring, accuracy computation"),
    ("train.py", "QLoRA fine-tuning with dynamic collation and loss masking"),
    ("inference.py", "Log-likelihood scoring on val/test, generates submission.csv"),
    ("pipeline.ipynb", "All-in-one Colab/Kaggle notebook with same logic"),
    ("slurm_train.sh", "SLURM job script for training + inference on A100"),
    ("slurm_infer.sh", "SLURM job script for inference only"),
    ("setup_env.sh", "Conda environment setup for HPC"),
    ("deploy_to_hpc.sh", "SCP deployment script from local to BigPurple"),
]

table = doc.add_table(rows=len(files) + 1, cols=2)
table.style = "Light Grid Accent 1"
table.alignment = WD_TABLE_ALIGNMENT.CENTER
table.rows[0].cells[0].text = "File"
table.rows[0].cells[1].text = "Purpose"
for r, (f, desc) in enumerate(files, 1):
    table.rows[r].cells[0].text = f
    table.rows[r].cells[1].text = desc

doc.add_paragraph("")

# ══════════════════════════════════════════════════════════════════
# 9. INFRASTRUCTURE
# ══════════════════════════════════════════════════════════════════
doc.add_heading("9. Compute Infrastructure", level=1)

table = doc.add_table(rows=4, cols=3)
table.style = "Light Grid Accent 1"
table.alignment = WD_TABLE_ALIGNMENT.CENTER
headers = ["Platform", "GPU", "Use"]
for i, h in enumerate(headers):
    table.rows[0].cells[i].text = h
infra = [
    ("Google Colab (free)", "Tesla T4 (16GB)", "Debug runs, pipeline validation"),
    ("NYU BigPurple HPC", "NVIDIA A100 80GB PCIe", "Full training and inference"),
    ("Local (MacBook)", "CPU only", "Code development and file management"),
]
for r, (a, b, c) in enumerate(infra, 1):
    table.rows[r].cells[0].text = a
    table.rows[r].cells[1].text = b
    table.rows[r].cells[2].text = c

doc.add_paragraph("")

doc.add_heading("9.1 Software Stack", level=2)
libs = [
    "PyTorch 2.10.0 (CUDA 12.8)",
    "Transformers 4.57.6",
    "PEFT 0.18.1 (LoRA adapters)",
    "bitsandbytes (4-bit quantization)",
    "accelerate (device management)",
    "SLURM (job scheduling on HPC)",
]
for lib in libs:
    doc.add_paragraph(lib, style="List Bullet")

# ══════════════════════════════════════════════════════════════════
# 10. KEY TAKEAWAYS
# ══════════════════════════════════════════════════════════════════
doc.add_heading("10. Key Takeaways", level=1)

takeaways = [
    ("Validate on small data first",
     "Running a debug mode with 100 samples caught three critical bugs before committing "
     "to hours of GPU time."),
    ("QLoRA enables efficient fine-tuning",
     "4-bit quantization reduced memory from ~2GB (FP16) to ~500MB for model weights, "
     "fitting within free-tier GPU limits while maintaining quality."),
    ("Log-likelihood scoring outperforms generation",
     "Direct probability comparison across choices is more reliable than parsing "
     "free-form generated text, which the base model produced inconsistently."),
    ("Overfitting is the primary challenge",
     "With only 3,109 training samples and 4.16M parameters, the model memorized "
     "training data quickly. Early stopping and regularization are essential."),
    ("Prompt format matters",
     "Using the model's native chat template format aligns the fine-tuning task "
     "with the model's pre-training distribution, potentially improving accuracy."),
    ("HPC vs Colab tradeoffs",
     "Colab is great for rapid prototyping but unreliable for long training runs. "
     "HPC provides consistent, high-performance compute but requires additional "
     "setup (SLURM scripts, environment management, file transfers)."),
]
for title_text, desc in takeaways:
    p = doc.add_paragraph()
    run = p.add_run(f"{title_text}: ")
    run.bold = True
    p.add_run(desc)


# ── Save ──────────────────────────────────────────────────────────
output_path = "/Users/jyotiyadav/Desktop/pixels-competition/Pixels_to_Predictions_Report.docx"
doc.save(output_path)
print(f"Report saved to: {output_path}")

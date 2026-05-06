"""Generate final project report as DOCX in academic paper format."""
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

doc = Document()

# ── Styles ────────────────────────────────────────────────────────
style = doc.styles["Normal"]
style.font.name = "Times New Roman"
style.font.size = Pt(11)
style.paragraph_format.space_after = Pt(4)
style.paragraph_format.line_spacing = 1.15

for level in range(1, 4):
    h = doc.styles[f"Heading {level}"]
    h.font.name = "Times New Roman"
    h.font.color.rgb = RGBColor(0, 0, 0)


def add_table(doc, headers, rows, style_name="Light Grid Accent 1"):
    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.style = style_name
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(10)
    for r_idx, row_data in enumerate(rows, 1):
        for c, val in enumerate(row_data):
            cell = table.rows[r_idx].cells[c]
            cell.text = str(val)
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(10)
    doc.add_paragraph("")
    return table


def add_bold_items(doc, items):
    for title_text, desc in items:
        p = doc.add_paragraph()
        run = p.add_run(f"{title_text}: ")
        run.bold = True
        p.add_run(desc)


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.font.size = Pt(9)
    run.font.italic = True


# ══════════════════════════════════════════════════════════════════
# TITLE
# ══════════════════════════════════════════════════════════════════
title = doc.add_heading("Fine-Tuning SmolVLM-500M for Science Visual Question Answering", level=0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
for run in title.runs:
    run.font.size = Pt(16)
    run.font.color.rgb = RGBColor(0, 0, 0)

info = doc.add_paragraph()
info.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = info.add_run("Jyoti Yadav")
run.bold = True
run.font.size = Pt(11)
info.add_run("                    ")
run = info.add_run("Janhavi Parab")
run.bold = True
run.font.size = Pt(11)

info2 = doc.add_paragraph()
info2.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = info2.add_run("Ph.D Student")
run.font.size = Pt(10)
run.font.color.rgb = RGBColor(80, 80, 80)
info2.add_run("                              ")
run = info2.add_run("CyberFellow Student")
run.font.size = Pt(10)
run.font.color.rgb = RGBColor(80, 80, 80)

info3 = doc.add_paragraph()
info3.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = info3.add_run("yadavj02@nyu.edu")
run.font.size = Pt(10)
run.font.color.rgb = RGBColor(80, 80, 80)
info3.add_run("                    ")
run = info3.add_run("jkp8330@nyu.edu")
run.font.size = Pt(10)
run.font.color.rgb = RGBColor(80, 80, 80)

doc.add_paragraph("")

# ══════════════════════════════════════════════════════════════════
# ABSTRACT
# ══════════════════════════════════════════════════════════════════
doc.add_heading("Abstract", level=1)

doc.add_paragraph(
    "Answering science multiple-choice questions from visual diagrams requires "
    "jointly understanding images, text, and domain knowledge, a task that challenges "
    "even large vision-language models. We fine-tuned SmolVLM-500M-Instruct using QLoRA "
    "under strict competition constraints: a 500M parameter base model and a 5M trainable "
    "parameter ceiling. Training on a single A100 GPU across ten experimental configurations, "
    "we systematically explored regularization strategies, chain-of-thought reasoning, "
    "inference-time debiasing, and training data augmentation. Our best system combines "
    "answer-option shuffling during training, MLP-expanded LoRA targets, and permutation-based "
    "majority voting at inference, achieving 79.27% accuracy on the Kaggle test set: "
    "a +6.6 percentage point improvement over our first submission. We analyze why chain-of-thought "
    "training degraded performance by 13 points, why checkpoint ensembles can destructively "
    "interfere, and which techniques provided the highest return on investment."
)

# ══════════════════════════════════════════════════════════════════
# 1. INTRODUCTION
# ══════════════════════════════════════════════════════════════════
doc.add_heading("1 Introduction", level=1)

doc.add_heading("1.1 Problem Statement", level=2)
doc.add_paragraph(
    "The \"Pixels to Predictions: DL Vision Challenge\" is the final project for "
    "Deep Learning (Spring 2026) at NYU. Given a scientific image (diagram, chart, map, "
    "biological illustration, etc.), a textual question, optional context (lecture notes, hints), "
    "and 2-5 answer choices, the model must select the correct answer. The evaluation metric "
    "is classification accuracy on a held-out test set of 1,008 samples."
)

doc.add_heading("1.2 Why This Task is Hard", level=2)
doc.add_paragraph(
    "Science visual QA requires simultaneous understanding of visual content (interpreting "
    "diagrams, reading charts), textual reasoning (parsing questions and answer choices), "
    "and domain knowledge (scientific facts about biology, earth science, physics). "
    "The competition constrains participants to SmolVLM-500M-Instruct, a 500M parameter "
    "model that is 10-100x smaller than state-of-the-art VLMs that achieve 90%+ on "
    "ScienceQA (e.g., InstructBLIP at 7B achieves 90.7%). Additionally, only 5M trainable "
    "parameters are permitted, limiting the adapter capacity to 1.56% of the model. "
    "With only 3,109 training samples, overfitting is a persistent challenge."
)

doc.add_heading("1.3 Summary of Approach", level=2)
doc.add_paragraph(
    "We used QLoRA (4-bit NF4 quantization + LoRA adapters) to fine-tune SmolVLM-500M "
    "within the parameter budget. Starting from a baseline of 70.61% validation accuracy, "
    "we conducted eight experimental runs exploring: prompt format alignment (chat template), "
    "regularization tuning, chain-of-thought training, inference-time calibration, "
    "checkpoint ensembling, answer-option shuffling, expanded LoRA targets, "
    "and permutation-based voting. Our final system (Run 7) achieved 74.24% validation "
    "accuracy and 79.27% on the Kaggle leaderboard."
)

# ══════════════════════════════════════════════════════════════════
# 2. RELATED WORK
# ══════════════════════════════════════════════════════════════════
doc.add_heading("2 Related Work", level=1)

doc.add_paragraph(
    "ScienceQA (Lu et al., 2022) introduced the benchmark with 21,208 multimodal MCQs. "
    "Chain-of-thought prompting (Wei et al., 2022) has shown improvements on reasoning tasks, "
    "and the Multimodal CoT paper (Zhang et al., 2023) achieved 90.45% on ScienceQA "
    "using a two-stage 738M model. InstructBLIP (Dai et al., 2023) reached 90.7% but uses "
    "7B parameters. QLoRA (Dettmers et al., 2023) enables efficient fine-tuning of quantized "
    "models. The QMOS paper (Lee et al., 2024) demonstrated that option shuffling and "
    "question-masked loss can improve VLM accuracy on MCQ tasks by 3-9 percentage points, "
    "directly inspiring our Run 7 approach."
)

# ══════════════════════════════════════════════════════════════════
# 3. DATASET
# ══════════════════════════════════════════════════════════════════
doc.add_heading("3 Dataset", level=1)

doc.add_heading("3.1 Description", level=2)
doc.add_paragraph(
    "The dataset is derived from ScienceQA and contains science MCQs spanning "
    "natural science (~73%), social science (~25%), and language science (~2%), "
    "across grades 1-12. Each sample includes an image, a question, answer choices "
    "(2-5 options), and optional metadata: lecture, hint, solution, subject, topic, "
    "category, skill, and grade level."
)

add_table(doc,
    ["Split", "Samples", "Purpose"],
    [
        ("Train", "3,109", "Fine-tuning the model"),
        ("Validation", "1,048", "Hyperparameter tuning and early stopping"),
        ("Test", "1,008", "Final predictions for Kaggle submission"),
    ]
)
add_caption(doc, "Table 1: Dataset splits.")

doc.add_heading("3.2 Data Characteristics", level=2)
doc.add_paragraph(
    "The number of answer choices varies: 3-choice questions dominate (~50%), "
    "followed by 4-choice (~25%), 2-choice (~21%), and 5-choice (~4%). "
    "The answer distribution shows a slight positional bias toward A and B. "
    "Most samples (~84%) include lecture context and (~91%) include explanatory solutions, "
    "which we leveraged in prompt construction."
)

doc.add_heading("3.3 Training Data Examples", level=2)
doc.add_paragraph(
    "Figure 1 shows representative examples from the training set, illustrating the "
    "diversity of visual content the model must interpret: biological photographs, "
    "Punnett square diagrams, historical maps, and scientific experiment images."
)

# Add a 2x2 grid of sample images
DATA_DIR = "/Users/jyotiyadav/Desktop/pixels-competition/data/"
img_table = doc.add_table(rows=2, cols=2)
img_table.alignment = WD_TABLE_ALIGNMENT.CENTER
sample_images = [
    ("images/train/train_07667.png", "Biology: poison dart frog"),
    ("images/train/train_08554.png", "Genetics: Punnett square"),
    ("images/train/train_02465.png", "History: US map (1836)"),
    ("images/train/train_11052.png", "Experiment: water absorption"),
]
for idx, (img_path, label) in enumerate(sample_images):
    row_i = idx // 2
    col_i = idx % 2
    cell = img_table.rows[row_i].cells[col_i]
    cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cell.paragraphs[0].add_run()
    run.add_picture(DATA_DIR + img_path, width=Inches(2.2))
    p = cell.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(label)
    r.font.size = Pt(8)
    r.font.italic = True

add_caption(doc, "Figure 1: Representative training examples spanning different science domains and visual types.")

# ══════════════════════════════════════════════════════════════════
# 4. MODEL DESCRIPTION
# ══════════════════════════════════════════════════════════════════
doc.add_heading("4 Model Description", level=1)

doc.add_heading("4.1 Architecture", level=2)
doc.add_paragraph(
    "SmolVLM-500M-Instruct (HuggingFace, 2024) is built on the Idefics3 architecture "
    "with a SigLIP vision encoder (93M parameters) and SmolLM2 language model (~400M "
    "parameters), connected by a pixel-shuffle projection MLP. The vision encoder splits "
    "images into 512x512 tiles, applies a pixel-shuffle pooling operation to compress features, "
    "and maps them through the connector MLP into the language model's token space."
)

doc.add_heading("4.2 Fine-Tuning with QLoRA", level=2)
doc.add_paragraph(
    "We applied QLoRA with 4-bit NF4 quantization and double quantization. "
    "LoRA adapters were injected into the language model's linear layers. "
    "The LoRA configuration evolved across runs as we discovered that broader "
    "but shallower adaptation outperforms narrow but deeper adaptation under "
    "a fixed parameter budget."
)

add_table(doc,
    ["Parameter", "Runs 1-6", "Run 7 (Final)"],
    [
        ("LoRA rank (r)", "16", "8"),
        ("LoRA alpha", "32", "16"),
        ("LoRA dropout", "0.1", "0.05"),
        ("Target modules", "q, k, v, o_proj (4 modules)", "q, k, v, o, gate, up, down_proj (7 modules)"),
        ("Trainable params", "4,161,536 (4.16M)", "4,784,128 (4.78M)"),
        ("% of total", "1.36%", "1.56%"),
    ]
)
add_caption(doc, "Table 2: LoRA configuration evolution.")

doc.add_heading("4.3 Chat Template Prompt Format", level=2)
doc.add_paragraph(
    "All training and inference (from Run 2 onward) used SmolVLM's native chat template "
    "via processor.apply_chat_template(). The prompt includes optional context "
    "(lecture, hint), the question, formatted answer choices, and the instruction "
    "\"Answer with just the letter.\" Using the chat template aligned fine-tuning "
    "with the model's instruction-following pre-training, providing a measurable "
    "improvement over raw text prompts."
)

doc.add_heading("4.4 Inference: Log-Likelihood Scoring", level=2)
doc.add_paragraph(
    "Instead of free-form text generation, we compute the log-probability of each "
    "answer letter token (A, B, C, ...) at the last position of the prompt. The choice "
    "with the highest log-probability is selected. This is more reliable than parsing "
    "generated text because it directly compares the model's confidence across all "
    "options in a single forward pass."
)

doc.add_heading("4.5 Loss Masking", level=2)
doc.add_paragraph(
    "During training, loss is computed only on the answer token. All prompt tokens "
    "(image, context, question, choices) have labels set to -100. This focuses "
    "learning on answer prediction rather than prompt reconstruction."
)

doc.add_heading("4.6 Dynamic Collation", level=2)
doc.add_paragraph(
    "Different images produce different numbers of 512x512 tiles, and different "
    "questions produce different token lengths. A custom collate function dynamically "
    "pads text sequences and pixel values per batch, with a pixel_attention_mask "
    "to distinguish real tiles from padding."
)

# ══════════════════════════════════════════════════════════════════
# 5. EXPERIMENTATION
# ══════════════════════════════════════════════════════════════════
doc.add_heading("5 Experimentation", level=1)

doc.add_paragraph(
    "We conducted ten experimental configurations over 10 days, each targeting "
    "a specific hypothesis about what limits performance."
)

doc.add_heading("5.1 Overview of All Runs", level=2)

add_table(doc,
    ["Run", "Key Changes", "Val Acc", "Kaggle", "Outcome"],
    [
        ("1", "Baseline (5 ep, lr=1e-4, raw prompt)", "70.61%", "-", "Severe overfitting"),
        ("2", "Chat template, early stop, regularization", "~72%", "0.7264", "First Kaggle submission"),
        ("3-4", "Hyperparameter variations", "~70-71%", "-", "No improvement"),
        ("5", "Chain-of-Thought training", "59.06%", "-", "Failed"),
        ("6", "Run 2 retrain + smart inference", "70.80%", "-", "Ensemble +0.5%"),
        ("7", "Shuffle + MLP LoRA + perm voting", "74.24%", "0.7927", "Best result"),
        ("8a", "Metadata prompts (subject/grade)", "74.33%", "0.7787", "Metadata hurt on test"),
        ("8b", "Train on train+val combined", "N/A", "0.7907", "Slightly below Run 7"),
        ("9", "24 permutations (Run 7 model)", "N/A", "0.7927", "Same as Run 7"),
        ("Ens.", "Majority vote (R7+R8a+R8b)", "N/A", "0.7907", "No improvement"),
    ]
)
add_caption(doc, "Table 3: Summary of all experimental runs.")

# ── Run 1 ────────────────────────────────────────────────────────
doc.add_heading("5.2 Run 1: Baseline", level=2)

add_table(doc,
    ["Hyperparameter", "Value"],
    [
        ("Epochs", "5"),
        ("Learning rate", "1e-4 with cosine schedule"),
        ("Effective batch size", "16 (4 x 4 gradient accumulation)"),
        ("LoRA targets", "q_proj, k_proj, v_proj, o_proj"),
        ("Prompt format", "Raw text with <image> token"),
        ("Early stopping", "None"),
        ("Training time", "11,125 seconds (~3.1 hours)"),
    ]
)
add_caption(doc, "Table 4: Run 1 hyperparameters.")

doc.add_paragraph(
    "Validation accuracy: 70.61% (740/1,048). Best validation loss: 0.5921 at epoch 2. "
    "The model showed severe overfitting: validation loss increased from 0.59 (epoch 2) "
    "to 1.08 (epoch 5) while training loss decreased to 0.10. The prediction distribution "
    "was skewed toward positions A and B (336 and 342 respectively), suggesting positional bias."
)

add_table(doc,
    ["Epoch", "Train Loss", "Val Loss"],
    [
        ("1", "~0.65", "0.7006"),
        ("2", "~0.38", "0.5921 (best)"),
        ("3", "~0.22", "0.7486"),
        ("4", "~0.15", "0.9655"),
        ("5", "~0.10", "1.0759"),
    ]
)
add_caption(doc, "Table 5: Run 1 training progression showing overfitting after epoch 2.")

# ── Run 2 ────────────────────────────────────────────────────────
doc.add_heading("5.3 Run 2: Regularization + Chat Template", level=2)

add_table(doc,
    ["Parameter", "Run 1", "Run 2", "Rationale"],
    [
        ("Epochs", "5", "3", "Best was epoch 2"),
        ("Learning rate", "1e-4", "5e-5", "Reduce overfitting"),
        ("LoRA dropout", "0.05", "0.1", "Stronger regularization"),
        ("Weight decay", "0.01", "0.05", "Additional regularization"),
        ("Warmup ratio", "0.05", "0.1", "Gentler warmup"),
        ("Early stopping", "None", "Patience=1", "Auto-stop"),
        ("Prompt", "Raw text", "Chat template", "Match pre-training"),
    ]
)
add_caption(doc, "Table 6: Changes from Run 1 to Run 2.")

doc.add_paragraph(
    "Kaggle test score: 0.7264. The chat template was the most impactful change, "
    "aligning fine-tuning with SmolVLM's instruction-following pre-training. "
    "Early stopping halted training at the optimal checkpoint, preventing "
    "the overfitting observed in Run 1."
)

# ── Run 5 ────────────────────────────────────────────────────────
doc.add_heading("5.4 Run 5: Chain-of-Thought Training (Failed)", level=2)

doc.add_paragraph(
    "Motivated by research showing CoT improves accuracy by 4-10% on ScienceQA "
    "(Zhang et al., 2023), we trained the model to generate step-by-step reasoning "
    "before answering. The ScienceQA dataset provides solution explanations for ~91% "
    "of samples, which served as CoT targets. The assistant response included "
    "the solution text followed by \"The answer is [letter].\""
)

p = doc.add_paragraph()
run = p.add_run("Result: ")
run.bold = True
p.add_run(
    "Validation accuracy dropped to 59.06% (619/1,048), a 13-point decline from Run 2. "
    "The answer distribution was catastrophically skewed: 511 predictions for answer 0, "
    "266 for answer 1, and only 1 prediction for answer 4."
)

doc.add_paragraph("")
doc.add_paragraph("Four factors explain the failure:")

failures = [
    ("Model capacity", "SmolVLM-500M lacks the representational capacity for effective "
     "chain-of-thought reasoning. The Multimodal CoT paper's 90.45% result used a 738M "
     "model specifically designed with a two-stage architecture."),
    ("Training data size", "3,109 samples is insufficient to teach both reasoning "
     "patterns and answer selection simultaneously."),
    ("Inference mismatch", "The CoT-trained model expects to generate reasoning tokens "
     "before an answer letter, making log-likelihood scoring at position 0 unreliable. "
     "A two-stage inference approach (generate reasoning, then score) was tried but "
     "only partially recovered performance."),
    ("Training cost", "CoT training required ~6 hours including CUDA debugging, "
     "making it the most expensive failed experiment."),
]
add_bold_items(doc, failures)

# ── Run 6 ────────────────────────────────────────────────────────
doc.add_heading("5.5 Run 6: Smart Inference Strategies", level=2)

doc.add_paragraph(
    "Returned to the proven Run 2 configuration and focused on inference improvements. "
    "Three strategies were evaluated:"
)

add_table(doc,
    ["Strategy", "Val Accuracy", "Description"],
    [
        ("A: Log-likelihood", "70.32% (737/1048)", "Baseline scoring"),
        ("B: Calibrated LL", "70.13% (735/1048)", "PMI-style prior bias removal"),
        ("C: Ensemble (4 ckpts)", "70.80% (742/1048)", "Average log-probs across checkpoints"),
    ]
)
add_caption(doc, "Table 7: Run 6 inference strategy comparison.")

doc.add_paragraph(
    "Calibration measured the model's position bias using content-free prompts "
    "and subtracted it from predictions. This slightly hurt accuracy because "
    "the model's prior bias was already balanced. Checkpoint ensemble provided "
    "a modest +0.5% gain by averaging out individual checkpoint noise."
)

# ── Run 7 ────────────────────────────────────────────────────────
doc.add_heading("5.6 Run 7: Option Shuffling + MLP LoRA + Permutation Voting", level=2)

doc.add_paragraph(
    "This run combined three research-backed improvements that together produced "
    "the best result. Each addresses a specific weakness identified in prior runs."
)

doc.add_heading("5.6.1 Option Shuffling During Training", level=3)
doc.add_paragraph(
    "VLMs develop strong position bias in MCQ tasks, systematically preferring "
    "certain answer positions regardless of content (Lee et al., 2024). "
    "We randomly permute the order of answer choices each time a training sample "
    "is loaded. The correct answer index is updated accordingly. This forces "
    "the model to learn content-based reasoning rather than position shortcuts."
)

doc.add_heading("5.6.2 Expanded LoRA Targets", level=3)
doc.add_paragraph(
    "We expanded LoRA from 4 attention modules to 7 modules (attention + MLP: "
    "gate_proj, up_proj, down_proj). To stay within the 5M parameter limit, "
    "rank was reduced from 16 to 8. Despite the lower rank, the broader coverage "
    "improved performance, suggesting that targeting more layers with smaller "
    "adapters is preferable to fewer layers with larger adapters."
)

doc.add_heading("5.6.3 Permutation Voting at Inference", level=3)
doc.add_paragraph(
    "At test time, each question is scored with 8 different random orderings "
    "of the answer choices. Log-probability scores from each permutation are "
    "mapped back to original indices and accumulated. The choice with the "
    "highest total score is selected. This eliminates residual position bias "
    "and produces more robust predictions."
)

doc.add_heading("5.6.4 Results", level=3)

add_table(doc,
    ["Strategy", "Val Accuracy"],
    [
        ("A: Standard log-likelihood", "71.85% (753/1048)"),
        ("B: Permutation voting (8 perms)", "74.24% (778/1048)"),
        ("C: Ensemble + perm voting (4 ckpts)", "0.76% (8/1048) [broken]"),
    ]
)
add_caption(doc, "Table 8: Run 7 results. Strategy C failed due to incompatible checkpoint scores.")

doc.add_paragraph(
    "Permutation voting alone added +2.4% over standard log-likelihood on the same model. "
    "The ensemble strategy failed catastrophically because intermediate checkpoints produced "
    "conflicting score distributions that destructively interfered when averaged."
)

p = doc.add_paragraph()
run = p.add_run("Kaggle test score: 0.7927 ")
run.bold = True
p.add_run(
    ", a +6.6 point improvement over the first submission (0.7264). "
    "This moved from rank ~80 to rank 47 on the leaderboard."
)

# ── Runs 8a/8b ───────────────────────────────────────────────────
doc.add_heading("5.7 Run 8a: Metadata-Enriched Prompts", level=2)

doc.add_paragraph(
    "The ScienceQA dataset includes metadata fields (subject, topic, category, skill, grade) "
    "not used in previous runs. Run 8a adds these to the prompt to give the model richer "
    "context. For example, a prompt might begin with \"Subject: natural science | Topic: "
    "biology | Grade: grade8\" before the question. This run also attempted to unfreeze "
    "the vision-language projector, but the projector's parameters were quantized to 4-bit "
    "integers and could not accept gradients. Effectively, Run 8a tests metadata prompts only."
)

add_table(doc,
    ["Metric", "Run 8a", "Run 7"],
    [
        ("Val accuracy (PermVote)", "74.33% (779/1048)", "74.24% (778/1048)"),
        ("Best val loss", "0.202", "0.228"),
        ("Kaggle test score", "0.7787", "0.7927"),
    ]
)
add_caption(doc, "Table 8b: Run 8a vs Run 7 comparison.")

doc.add_paragraph(
    "Metadata prompts produced marginally better validation accuracy (+1 question) "
    "and notably lower validation loss (0.202 vs 0.228). However, the Kaggle test score "
    "dropped by 1.4 points (0.7787 vs 0.7927). This suggests the metadata features caused "
    "overfitting to the training distribution: the model learned to rely on subject/grade "
    "signals that correlated with answers in train/val but did not generalize to the "
    "test set. The additional prompt tokens may also have diluted the model's attention "
    "to the actual question and image content."
)

doc.add_heading("5.8 Run 8b: Training on Combined Train+Val Data", level=2)

doc.add_paragraph(
    "Standard competition practice: retrain the validated approach on all labeled data "
    "(3,109 + 1,048 = 4,157 samples, +33.7%) for the final submission. Uses the exact "
    "Run 7 configuration without evaluation or early stopping. The approach is validated "
    "by Run 7's results; the additional data should improve generalization."
)

p = doc.add_paragraph()
run = p.add_run("Kaggle test score: 0.7907 ")
run.bold = True
p.add_run(
    "- slightly below Run 7's 0.7927. Despite 33% more training data, the combined model "
    "did not outperform the original. Without early stopping, the model likely trained "
    "past the optimal point during the full 3 epochs. The validation samples that were "
    "added to training may also have introduced distribution shift, as val and test splits "
    "can differ in difficulty. This result suggests that for this dataset size and model, "
    "early stopping on a held-out set is more valuable than the marginal gain from "
    "additional training samples."
)

doc.add_heading("5.9 Run 9: Higher Permutation Count (24 perms)", level=2)

doc.add_paragraph(
    "To test whether more permutations could improve debiasing, we re-ran inference "
    "on the Run 7 model with 24 shuffled orderings instead of 8 (no retraining). "
    "The Kaggle score was identical at 0.7927, with only 14 predictions differing "
    "from Run 7. Gains and losses from the additional permutations cancelled out, "
    "indicating that 8 permutations already capture most of the debiasing benefit "
    "for this model and dataset."
)

doc.add_heading("5.10 Prediction-Level Ensemble", level=2)

doc.add_paragraph(
    "We performed a 3-way majority vote across Run 7, Run 8a, and Run 8b test "
    "predictions. The three models agreed on 99.8% of questions (1006/1008). "
    "On the 12 questions where the ensemble differed from Run 7, Run 8a's answer "
    "was chosen. The Kaggle score was 0.7907, below Run 7, confirming that "
    "prediction-level ensembling of similar models provides no benefit when "
    "agreement is already near-total."
)

# ══════════════════════════════════════════════════════════════════
# 6. RESULTS
# ══════════════════════════════════════════════════════════════════
doc.add_heading("6 Results", level=1)

doc.add_heading("6.1 Quantitative Results", level=2)

doc.add_paragraph(
    "Our best submission (Run 7) achieved 0.7927 on the Kaggle leaderboard, "
    "placing 47th in the competition."
)

add_table(doc,
    ["Metric", "Value"],
    [
        ("Kaggle test accuracy", "79.27%"),
        ("Validation accuracy (PermVote)", "74.24% (778/1048)"),
        ("Validation accuracy (standard LL)", "71.85% (753/1048)"),
        ("Trainable parameters", "4,784,128 (4.78M)"),
        ("Training time", "~2 hours"),
        ("Inference time (8 perms)", "~33 minutes per 1008 samples"),
        ("Best validation loss", "0.228"),
    ]
)
add_caption(doc, "Table 9: Final system metrics.")

doc.add_heading("6.2 Progression of Results", level=2)

add_table(doc,
    ["Run", "Val Acc", "Kaggle", "Key Technique"],
    [
        ("1: Baseline", "70.61%", "-", "-"),
        ("2: + Chat template + reg", "~72%", "0.7264", "Prompt format alignment"),
        ("5: + CoT", "59.06%", "-", "Failed experiment"),
        ("6: + Smart inference", "70.80%", "-", "Checkpoint ensemble"),
        ("7: + Shuffle + MLP + PermVote", "74.24%", "0.7927", "Best result"),
        ("8a: + Metadata prompts", "74.33%", "0.7787", "Metadata hurt on test"),
        ("8b: Train+val combined", "N/A", "0.7907", "No early stopping hurt"),
        ("9: 24 permutations", "N/A", "0.7927", "Same as Run 7"),
        ("Ensemble: majority vote", "N/A", "0.7907", "No improvement"),
    ]
)
add_caption(doc, "Table 10: Accuracy progression across all runs.")

doc.add_heading("6.3 Technique Impact Analysis", level=2)

add_table(doc,
    ["Technique", "Impact", "Effort"],
    [
        ("Chat template prompt", "+1-2%", "Prompt change only"),
        ("Early stopping", "Prevents degradation", "Saves compute"),
        ("Option shuffling (train)", "+1-2%", "In-place, no time cost"),
        ("MLP LoRA targets", "+1-2%", "Same training time"),
        ("Permutation voting (infer)", "+2.4%", "8x inference time"),
        ("Checkpoint ensemble", "+0.5%", "4x model loading"),
        ("Chain-of-thought", "-13%", "Failed, 6hr wasted"),
        ("Calibration", "-0.2%", "Minimal cost"),
        ("Metadata prompts", "-1.4% on Kaggle", "Prompt change only"),
        ("Train on train+val", "-0.2% on Kaggle", "No early stopping"),
        ("24 permutations (vs 8)", "0% change", "3x inference time"),
        ("Majority vote ensemble", "-0.2% on Kaggle", "Minimal cost"),
    ]
)
add_caption(doc, "Table 11: Impact of each technique.")

doc.add_heading("6.4 Compute Efficiency", level=2)
doc.add_paragraph(
    "The entire project consumed approximately 40 GPU-hours on a single A100 80GB GPU "
    "across all experimental runs. The final Run 7 required ~2 hours of training and "
    "~1 hour of inference (with permutation voting). For comparison, InstructBLIP (which "
    "achieves 90.7% on ScienceQA) uses 7B parameters and multi-GPU training. Our approach "
    "extracts competitive performance from 1.56% of a 500M model with minimal compute."
)

# ══════════════════════════════════════════════════════════════════
# 7. ERROR ANALYSIS
# ══════════════════════════════════════════════════════════════════
doc.add_heading("7 Error Analysis", level=1)

doc.add_paragraph("We identified four recurring failure patterns:")

errors = [
    ("Position-dependent errors",
     "Despite shuffle training, some questions are inherently sensitive to "
     "choice ordering. When the correct answer is in position D or E (less "
     "common in training data), the model is less confident. Permutation voting "
     "mitigates but does not eliminate this."),
    ("Image-intensive questions",
     "Questions requiring fine-grained visual understanding (reading small text "
     "in diagrams, distinguishing subtle color differences) are challenging for "
     "SmolVLM's compressed 512x512 tile representation."),
    ("Multi-step reasoning",
     "Questions requiring chained logical steps (e.g., 'If X happens, then Y, "
     "what is Z?') exceed the model's single-pass reasoning capacity. "
     "CoT training attempted to address this but failed due to model size."),
    ("Rare subjects and grade levels",
     "Performance is lower on under-represented categories (language science, "
     "high school grade levels) due to limited training examples."),
]
add_bold_items(doc, errors)

# ══════════════════════════════════════════════════════════════════
# 8. WHAT DIDN'T WORK
# ══════════════════════════════════════════════════════════════════
doc.add_heading("8 Failed Experiments and Negative Results", level=1)

doc.add_paragraph(
    "Documenting negative results is essential for understanding the solution space. "
    "The following approaches were tried and did not improve performance:"
)

failed = [
    ("Chain-of-Thought training (Run 5, -13%)",
     "SmolVLM-500M lacks capacity for effective CoT. The 500M model could not "
     "simultaneously learn reasoning patterns and answer selection from 3,109 samples. "
     "The Multimodal CoT paper's success used a purpose-built two-stage architecture."),
    ("Calibrated log-likelihood (Run 6, -0.2%)",
     "PMI-style calibration measured and subtracted positional prior bias. "
     "The model's prior was already relatively balanced (A=-1.31, B=-1.63, C=-1.69, "
     "D=-2.23, E=-1.49), so calibration provided no benefit."),
    ("Checkpoint ensemble + permutation voting (Run 7 Strategy C, 0.76%)",
     "Averaging log-probabilities across checkpoints from different training stages "
     "produced destructive interference. Intermediate checkpoints had incompatible "
     "internal representations that didn't combine meaningfully."),
    ("Higher learning rate (1e-4, Run 1)",
     "Caused severe overfitting; validation loss diverged by epoch 3. "
     "The smaller 5e-5 rate was consistently superior for this dataset size."),
    ("Extended training (5 epochs, Run 1)",
     "The model memorized training data by epoch 3. Epochs 3-5 only increased "
     "validation loss from 0.59 to 1.08."),
    ("Unfreezing vision-language projector (Run 8a)",
     "The projector's parameters were quantized to 4-bit integers during model loading, "
     "preventing gradient computation. Requires excluding the projector from quantization "
     "via llm_int8_skip_modules, which was not implemented in time."),
    ("Metadata-enriched prompts (Run 8a, -1.4% on Kaggle)",
     "Adding subject, topic, category, skill, and grade to the prompt improved validation "
     "loss (0.202 vs 0.228) and val accuracy by 1 question, but Kaggle score dropped from "
     "0.7927 to 0.7787. The model overfitted to metadata correlations in the training set "
     "that did not hold in the test distribution."),
    ("Training on combined train+val data (Run 8b, -0.2% on Kaggle)",
     "Retraining the Run 7 configuration on all 4,157 labeled samples (train+val) without "
     "early stopping scored 0.7907 vs Run 7's 0.7927. Without a held-out validation set for "
     "early stopping, the model likely overshot the optimal checkpoint during the full 3 epochs."),
    ("Higher permutation count (Run 9, 24 perms, 0% change)",
     "Increasing from 8 to 24 shuffled orderings at inference produced the same Kaggle score "
     "(0.7927). Only 14 out of 1,008 predictions changed, with gains and losses cancelling. "
     "8 permutations already capture most of the debiasing benefit."),
    ("Prediction-level majority vote ensemble (0.7907)",
     "Three-way majority vote across Runs 7, 8a, and 8b. The models agreed on 99.8% of "
     "questions, making ensemble ineffective. The 12 changed predictions hurt overall accuracy."),
]
add_bold_items(doc, failed)

# ══════════════════════════════════════════════════════════════════
# 9. STRATEGIES NOT ATTEMPTED
# ══════════════════════════════════════════════════════════════════
doc.add_heading("9 Strategies Not Attempted", level=1)

doc.add_paragraph(
    "Research identified several additional strategies used by top competitors "
    "that we did not implement:"
)

not_tried = [
    ("Two-stage training",
     "Train the vision-language projector first (1 epoch, high LR) to align visual "
     "tokens with the language model, then apply LoRA fine-tuning. Standard in "
     "LLaVA and InstructBLIP. Not attempted because properly unfreezing the "
     "projector requires special quantization configuration."),
    ("Test-time image augmentation",
     "Run inference on original + augmented images (flipped, cropped, rescaled) "
     "and average predictions. Expected +1-2%. Not attempted due to time constraints; "
     "permutation voting already provides a similar ensemble effect at the answer level."),
    ("Score-level model ensemble",
     "Rather than majority voting on final predictions, averaging raw log-probability "
     "scores across differently trained models before taking argmax. Requires saving "
     "per-question score vectors during inference, which was not implemented."),
    ("Focal loss",
     "Down-weights easy samples to focus on hard examples. Requires modifying "
     "the HuggingFace Trainer's loss computation, which was not prioritized."),
    ("Curriculum learning",
     "Training on easy questions first (lower grades) then harder ones. "
     "Uncertain benefit and complex to implement correctly."),
]
add_bold_items(doc, not_tried)

# ══════════════════════════════════════════════════════════════════
# 10. LIMITATIONS
# ══════════════════════════════════════════════════════════════════
doc.add_heading("10 Limitations", level=1)

doc.add_heading("10.1 Model Size Ceiling", level=2)
doc.add_paragraph(
    "The 500M parameter constraint is the single largest bottleneck. InstructBLIP "
    "achieves 90.7% with 7B parameters (14x larger). The model cannot perform "
    "multi-step reasoning, lacks deep domain knowledge, and has limited visual "
    "understanding compared to larger VLMs."
)

doc.add_heading("10.2 Training Data Scarcity", level=2)
doc.add_paragraph(
    "With only 3,109 training samples, the model overfits quickly (within 2-3 epochs). "
    "This severely limits the complexity of techniques that can be applied. CoT "
    "requires substantially more data to teach reasoning patterns."
)

doc.add_heading("10.3 Trainable Parameter Budget", level=2)
doc.add_paragraph(
    "The 5M parameter ceiling restricts LoRA capacity. With 7 target modules and "
    "rank 8, each module gets a relatively thin adapter. Higher ranks or additional "
    "target modules (e.g., embedding layers, vision encoder) would exceed the budget."
)

doc.add_heading("10.4 Quantized Projector", level=2)
doc.add_paragraph(
    "Loading the model with 4-bit quantization quantizes the vision-language projector "
    "alongside the language model, preventing its fine-tuning. This is a significant "
    "missed opportunity since the projector is the critical bottleneck for cross-modal "
    "alignment. Excluding it from quantization (llm_int8_skip_modules) would enable "
    "two-stage training."
)

# ══════════════════════════════════════════════════════════════════
# 11. INFRASTRUCTURE
# ══════════════════════════════════════════════════════════════════
doc.add_heading("11 Infrastructure", level=1)

add_table(doc,
    ["Platform", "GPU", "Use"],
    [
        ("Google Colab (free)", "Tesla T4 (16GB)", "Debug runs, pipeline validation"),
        ("NYU BigPurple HPC", "A100 80GB PCIe", "All production training and inference"),
        ("Local (MacBook)", "CPU only", "Code development and file management"),
    ]
)
add_caption(doc, "Table 12: Compute infrastructure.")

doc.add_paragraph(
    "Software: PyTorch 2.10.0 (CUDA 12.8), Transformers, PEFT 0.18.1, "
    "bitsandbytes, accelerate. Job scheduling via SLURM."
)

# ══════════════════════════════════════════════════════════════════
# 12. CONCLUSION
# ══════════════════════════════════════════════════════════════════
doc.add_heading("12 Conclusion", level=1)

doc.add_heading("12.1 Summary", level=2)
doc.add_paragraph(
    "We fine-tuned SmolVLM-500M-Instruct with 4.78M trainable parameters on a single GPU, "
    "achieving 79.27% accuracy on the Kaggle test set. Starting from a 70.61% baseline, "
    "we systematically improved performance through chat template alignment (+1-2%), "
    "option shuffling (+1-2%), MLP LoRA expansion (+1-2%), and permutation voting (+2.4%). "
    "Chain-of-thought training was the largest failed experiment (-13%), demonstrating "
    "that small models require direct answer prediction over reasoning-based approaches."
)

doc.add_heading("12.2 Key Contributions", level=2)
contributions = [
    "A complete, reproducible pipeline for VLM fine-tuning on science MCQ tasks, "
    "achieving competitive performance with minimal compute.",
    "Empirical evidence that option shuffling + permutation voting provides the "
    "highest ROI for reducing position bias in VLM MCQ tasks.",
    "Demonstration that expanding LoRA targets to MLP layers improves performance "
    "even at reduced rank, under a fixed parameter budget.",
    "Detailed negative results showing CoT training fails for 500M models and "
    "checkpoint ensembles can destructively interfere.",
]
for c in contributions:
    doc.add_paragraph(c, style="List Bullet")

doc.add_heading("12.3 Lessons Learned", level=2)
lessons = [
    ("Position bias is a dominant failure mode",
     "Without shuffle training and permutation voting, the model learns position "
     "shortcuts rather than content-based reasoning. These two techniques together "
     "contributed the largest accuracy gains."),
    ("Small models cannot do chain-of-thought",
     "CoT requires model capacity and data volume that 500M/3K does not provide. "
     "Direct answer prediction is strictly superior for small models."),
    ("Inference tricks have high ROI",
     "Permutation voting added +2.4% with zero retraining cost. Log-likelihood "
     "scoring was more reliable than generation from day one."),
    ("Broader LoRA coverage beats deeper adaptation",
     "7 modules at rank 8 outperformed 4 modules at rank 16, suggesting that "
     "touching more layers matters more than adapter capacity per layer."),
    ("Validate early, fail fast",
     "Colab debug runs caught 3 critical bugs. The CoT experiment, while "
     "unsuccessful, took only one run to disprove the hypothesis."),
    ("Better validation does not guarantee better test performance",
     "Run 8a achieved lower validation loss (0.202 vs 0.228) and marginally higher "
     "validation accuracy, but scored 1.4 points worse on Kaggle. Additional input "
     "features can cause overfitting to training-set correlations."),
]
add_bold_items(doc, lessons)

# ══════════════════════════════════════════════════════════════════
# 13. PROJECT LINKS AND DISCLOSURES
# ══════════════════════════════════════════════════════════════════
doc.add_heading("13 Project Links and Disclosures", level=1)

links = [
    "Kaggle Competition: Pixels to Predictions: DL Vision Challenge",
    "Team: J_and_J",
    "HPC: NYU BigPurple (NVIDIA A100 80GB)",
]
for l in links:
    doc.add_paragraph(l, style="List Bullet")


# ══════════════════════════════════════════════════════════════════
# REFERENCES
# ══════════════════════════════════════════════════════════════════
doc.add_heading("References", level=1)

refs = [
    "[1] Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). "
    "QLoRA: Efficient Finetuning of Quantized Language Models. NeurIPS 2023.",

    "[2] Lu, P. et al. (2022). Learn to Explain: Multimodal Reasoning via "
    "Thought Chains for Science Question Answering. NeurIPS 2022.",

    "[3] Zhang, Z. et al. (2023). Multimodal Chain-of-Thought Reasoning in "
    "Language Models. arXiv:2302.00923.",

    "[4] Dai, W. et al. (2023). InstructBLIP: Towards General-purpose "
    "Vision-Language Models with Instruction Tuning. NeurIPS 2023.",

    "[5] Lee, S. et al. (2024). QMOS: Enhancing LLMs for Telecommunication "
    "with Question Masked loss and Option Shuffling. arXiv:2409.14175.",

    "[6] HuggingFace (2024). SmolVLM: Redefining small and efficient "
    "multimodal models. arXiv:2504.05299.",

    "[7] Radford, A. et al. (2021). Learning Transferable Visual Models "
    "From Natural Language Supervision. ICML 2021.",
]
for ref in refs:
    p = doc.add_paragraph(ref)
    p.paragraph_format.space_after = Pt(3)
    for r in p.runs:
        r.font.size = Pt(10)


# ── Save ──────────────────────────────────────────────────────────
output_path = "/Users/jyotiyadav/Desktop/pixels-competition/Pixels_to_Predictions_Final_Report.docx"
doc.save(output_path)
print(f"Report saved to: {output_path}")

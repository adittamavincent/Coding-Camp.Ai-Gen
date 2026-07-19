"""
scripts/build_submission.py
===========================
Builds self-contained submission notebooks and packages them as a zip.

Output
------
  <root>/*.ipynb                          – standalone notebooks (upload directly to Colab)
  PGABL_Vincent_Nuridzati_Adittama.zip   – submission zip with flat structure:
      Fine-tuning_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb
      GRPO_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb
      RAG_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb
      link_huggingface.txt
      requirements.txt

Each notebook is fully self-contained:
  - All src/ helper code is inlined — no Drive mount, no git clone, no src/ imports.
  - Colab secrets panel (🔑) replaces .env / Drive for credentials.
  - pip install logs are visible (no -q suppression).
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDENT_NAME = "Vincent_Nuridzati_Adittama"
OUT_ZIP = ROOT / f"PGABL_{STUDENT_NAME}.zip"

# ---------------------------------------------------------------------------
# Helper: read every src/ module as plain text (strip `from __future__` and
# module-level docstrings so they compose cleanly when inlined).
# ---------------------------------------------------------------------------

def _read_src(rel: str) -> str:
    return (ROOT / "src" / rel).read_text(encoding="utf-8")


def _strip_module_boilerplate(src: str) -> str:
    """Remove `from __future__ import annotations` – handled at cell top."""
    lines = src.splitlines()
    out = []
    skip_next_blank = False
    for line in lines:
        if line.strip() == "from __future__ import annotations":
            skip_next_blank = True
            continue
        if skip_next_blank and line.strip() == "":
            skip_next_blank = False
            continue
        skip_next_blank = False
        out.append(line)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Inline code blocks – these replace all `from src.X import Y` calls.
# ---------------------------------------------------------------------------

INLINE_UTILS = _strip_module_boilerplate(_read_src("utils.py"))
INLINE_CONFIG = _strip_module_boilerplate(_read_src("config.py"))
INLINE_DATASET_FORMATTING = _strip_module_boilerplate(_read_src("dataset_formatting.py"))
INLINE_TRAINER_COMPAT = _strip_module_boilerplate(_read_src("trainer_compat.py"))
INLINE_RAG_GENERATOR = _strip_module_boilerplate(_read_src("rag_generator.py"))
INLINE_RAG_LOADER = _strip_module_boilerplate(_read_src("rag_loader.py"))
INLINE_RAG_RETRIEVER = _strip_module_boilerplate(_read_src("rag_retriever.py"))
INLINE_RAG_INTERFACE = _strip_module_boilerplate(_read_src("rag_interface.py"))


# ---------------------------------------------------------------------------
# Cell builders
# ---------------------------------------------------------------------------

def _lines(text: str) -> list[str]:
    """Convert plain text to notebook source list (each line ends with \\n except last)."""
    rows = text.splitlines()
    if not rows:
        return [""]
    return [r + "\n" for r in rows[:-1]] + [rows[-1]]


def _md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text.strip())}


def _code_cell(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(text.strip()),
    }


# ---------------------------------------------------------------------------
# Shared install cell (no -q, visible logs)
# ---------------------------------------------------------------------------

INSTALL_CELL_FT = _code_cell("""\
import subprocess
import sys

IN_COLAB = "google.colab" in sys.modules

if IN_COLAB:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-U", "pip"])
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchaudio"], check=False)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-U", "unsloth"])
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-U",
        "transformers", "datasets", "accelerate", "peft", "trl",
        "bitsandbytes", "wandb", "huggingface_hub", "python-dotenv",
        "pandas", "evaluate", "rouge-score",
    ])
""")

INSTALL_CELL_GRPO = _code_cell("""\
import subprocess
import sys

IN_COLAB = "google.colab" in sys.modules

if IN_COLAB:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-U", "pip"])
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchaudio"], check=False)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-U", "unsloth"])
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-U",
        "transformers", "datasets", "accelerate", "peft", "trl",
        "bitsandbytes", "wandb", "huggingface_hub", "rouge-score",
        "python-dotenv",
    ])
""")

INSTALL_CELL_RAG = _code_cell("""\
import subprocess
import sys

IN_COLAB = "google.colab" in sys.modules

if IN_COLAB:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-U", "pip"])
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchaudio"], check=False)
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-U",
        "transformers", "accelerate", "bitsandbytes", "sentence-transformers",
        "langchain", "langchain-community", "langchain-huggingface",
        "langchain-text-splitters", "pypdf", "faiss-cpu", "rank-bm25",
        "gradio", "duckduckgo-search", "huggingface_hub", "python-dotenv",
    ])
""")


# ---------------------------------------------------------------------------
# Shared Colab-secrets / env setup cell (replaces the Drive-mount cell)
# ---------------------------------------------------------------------------

def _secrets_cell_ft() -> dict:
    return _code_cell("""\
import gc
import inspect
import os
import sys

import numpy as np
import pandas as pd
import torch

# ── Load secrets from Colab (add them via the 🔑 Secrets panel) ──────────
if "google.colab" in sys.modules:
    from google.colab import userdata
    for key in ["HF_TOKEN", "WANDB_API_KEY", "HF_MODEL_REPO"]:
        value = userdata.get(key)
        if value:
            os.environ[key] = value

# ── Config ────────────────────────────────────────────────────────────────
HF_TOKEN      = os.environ.get("HF_TOKEN", "")
WANDB_API_KEY = os.environ.get("WANDB_API_KEY", "")
HF_MODEL_REPO = os.environ.get("HF_MODEL_REPO", "adittamavincent/pgabl-legal-rag-assistant")
MODEL_NAME    = os.environ.get("MODEL_NAME",    "unsloth/Qwen2.5-1.5B-bnb-4bit")
SYSTEM_PROMPT = (
    "Kamu adalah asisten AI berbahasa Indonesia yang membantu menjawab "
    "pertanyaan pengguna dengan jelas, akurat, dan ringkas."
)

assert HF_TOKEN, "Set HF_TOKEN in Colab Secrets (🔑 panel)"
assert torch.cuda.is_available(), "CUDA GPU is required."

import wandb
from datasets import load_dataset
from huggingface_hub import login
from transformers import AutoTokenizer, TrainingArguments
from trl import SFTTrainer
from unsloth import FastLanguageModel

login(token=HF_TOKEN)

if WANDB_API_KEY:
    wandb.login(key=WANDB_API_KEY)
else:
    os.environ["WANDB_MODE"] = "disabled"

print("GPU:", torch.cuda.get_device_name(0))
print("HF_MODEL_REPO:", HF_MODEL_REPO)
print("MODEL_NAME:", MODEL_NAME)
""")


def _secrets_cell_grpo() -> dict:
    return _code_cell("""\
import inspect
import os
import re
import sys
from pathlib import Path

import torch

# ── Load secrets from Colab (add them via the 🔑 Secrets panel) ──────────
if "google.colab" in sys.modules:
    from google.colab import userdata
    for key in ["HF_TOKEN", "WANDB_API_KEY", "HF_MODEL_REPO", "HF_GRPO_REPO"]:
        value = userdata.get(key)
        if value:
            os.environ[key] = value

# ── Config ────────────────────────────────────────────────────────────────
HF_TOKEN      = os.environ.get("HF_TOKEN", "")
WANDB_API_KEY = os.environ.get("WANDB_API_KEY", "")
HF_MODEL_REPO = os.environ.get("HF_MODEL_REPO", "adittamavincent/pgabl-legal-rag-assistant")
HF_GRPO_REPO  = os.environ.get("HF_GRPO_REPO",  f"{HF_MODEL_REPO}-grpo")

assert HF_TOKEN, "Set HF_TOKEN in Colab Secrets (🔑 panel)"
assert torch.cuda.is_available(), "CUDA GPU is required."

import wandb
from datasets import load_dataset
from huggingface_hub import login
from trl import GRPOConfig, GRPOTrainer
from unsloth import FastLanguageModel

login(token=HF_TOKEN)

if WANDB_API_KEY:
    wandb.login(key=WANDB_API_KEY)
else:
    os.environ["WANDB_MODE"] = "disabled"

print("GPU:", torch.cuda.get_device_name(0))
print("HF_MODEL_REPO:", HF_MODEL_REPO)
print("HF_GRPO_REPO:", HF_GRPO_REPO)
""")


def _secrets_cell_rag() -> dict:
    return _code_cell("""\
import os
import sys
from pathlib import Path

import torch

# ── Load secrets from Colab (add them via the 🔑 Secrets panel) ──────────
if "google.colab" in sys.modules:
    from google.colab import userdata
    for key in ["HF_TOKEN", "HF_MODEL_REPO", "HF_GRPO_REPO"]:
        value = userdata.get(key)
        if value:
            os.environ[key] = value

# ── Config ────────────────────────────────────────────────────────────────
HF_TOKEN      = os.environ.get("HF_TOKEN", "")
HF_MODEL_REPO = os.environ.get("HF_MODEL_REPO", "adittamavincent/pgabl-legal-rag-assistant")
HF_GRPO_REPO  = os.environ.get("HF_GRPO_REPO",  f"{HF_MODEL_REPO}-grpo")
MODEL_REPO    = HF_GRPO_REPO or HF_MODEL_REPO

# RAG config
SYSTEM_PROMPT        = "Kamu adalah asisten AI berbahasa Indonesia."
PARENT_CHUNK_SIZE    = 2000
PARENT_CHUNK_OVERLAP = 250
CHILD_CHUNK_SIZE     = 500
CHILD_CHUNK_OVERLAP  = 80
SEMANTIC_WEIGHT      = 0.65
BM25_WEIGHT          = 0.35
K_INITIAL            = 5
MAX_NEW_TOKENS       = 512
TEMPERATURE          = 0.2
TOP_P                = 0.9
REPETITION_PENALTY   = 1.1

assert HF_TOKEN, "Set HF_TOKEN in Colab Secrets (🔑 panel)"

from huggingface_hub import login
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
login(token=HF_TOKEN)

print("MODEL_REPO:", MODEL_REPO)
""")


# ---------------------------------------------------------------------------
# PDF upload cell for RAG (replaces Drive dependency for PDFs)
# ---------------------------------------------------------------------------

PDF_UPLOAD_CELL = _code_cell("""\
# Upload your 4 legal PDF files here.
# In Colab: use the Files panel (📁) to upload, then set PDF_DIR below.
# Alternatively run: from google.colab import files; files.upload()

import os
from pathlib import Path

# Option A – upload to /content/rag_pdfs manually via the Files panel
PDF_DIR = Path("/content/rag_pdfs")
PDF_DIR.mkdir(parents=True, exist_ok=True)

# Option B – mount Drive and point to your PDFs folder
# from google.colab import drive
# drive.mount("/content/drive")
# PDF_DIR = Path("/content/drive/MyDrive/rag_pdfs")

pdf_files = sorted(PDF_DIR.glob("*.pdf"))
print(f"Found {len(pdf_files)} PDF(s) in {PDF_DIR}:")
for p in pdf_files:
    print(" -", p.name)

assert len(pdf_files) >= 4, (
    f"Need at least 4 PDF files in {PDF_DIR}. "
    "Upload: PP 35/2021, PP 5/2021, PP 51/2023, UU 6/2023"
)
""")


# ---------------------------------------------------------------------------
# Build Fine-tuning notebook
# ---------------------------------------------------------------------------

def build_finetuning_notebook() -> dict:
    helpers_src = "\n\n# " + "─" * 70 + "\n".join([
        "",
        "# ── Helpers (inlined from src/) ──────────────────────────────────────────\n",
        "# " + "─" * 70,
        "",
        "# ── utils.py ─────────────────────────────────────────────────────────────",
        INLINE_UTILS,
        "",
        "# ── config.py ────────────────────────────────────────────────────────────",
        INLINE_CONFIG,
        "",
        "# ── dataset_formatting.py ────────────────────────────────────────────────",
        INLINE_DATASET_FORMATTING,
        "",
        "# ── trainer_compat.py ────────────────────────────────────────────────────",
        INLINE_TRAINER_COMPAT,
    ])


    # ── cell: dataset preview ──────────────────────────────────────────────
    dataset_cell = _code_cell("""\
dataset = load_dataset("Ichsan2895/alpaca-gpt4-indonesian", split="train")

print(dataset)
print("Column names:", dataset.column_names)
print("Raw example:")
safe_json_print(dataset[0])
""")

    # ── cell: preview tokenized format ────────────────────────────────────
    preview_cell = _code_cell("""\
max_seq_length = 2048


def cuda_supports_bf16() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 8 and torch.cuda.is_bf16_supported()


dtype = torch.bfloat16 if cuda_supports_bf16() else torch.float16 if torch.cuda.is_available() else None
load_in_4bit = True
print("Model dtype:", dtype)

if "dataset" not in globals():
    dataset = load_dataset("Ichsan2895/alpaca-gpt4-indonesian", split="train")

preview_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)


def map_row(row):
    return format_row_to_text(row, preview_tokenizer, SYSTEM_PROMPT)


mapped_dataset = dataset.map(map_row)

print("Mapped example with special tokens:")
safe_json_print({
    "instruction": mapped_dataset[0]["instruction"],
    "input": mapped_dataset[0]["input"],
    "output": mapped_dataset[0]["output"],
    "text": mapped_dataset[0]["text"][:2000],
})

assert "text" in mapped_dataset.column_names
assert "<|im_start|>" in mapped_dataset[0]["text"] or "<|start_header_id|>" in mapped_dataset[0]["text"]
""")

    # ── cell: train/eval split ─────────────────────────────────────────────
    split_cell = _code_cell("""\
if "mapped_dataset" not in globals():
    if "dataset" not in globals():
        dataset = load_dataset("Ichsan2895/alpaca-gpt4-indonesian", split="train")
    if "preview_tokenizer" not in globals():
        preview_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

    def map_row(row):
        return format_row_to_text(row, preview_tokenizer, SYSTEM_PROMPT)

    mapped_dataset = dataset.map(map_row)

splits = mapped_dataset.train_test_split(test_size=0.02, seed=3407)
train_dataset = splits["train"]
eval_dataset = splits["test"]

print(train_dataset)
print(eval_dataset)
""")

    # ── cell: trainer builders ─────────────────────────────────────────────
    builders_cell = _code_cell("""\
def build_training_args(output_dir: str, learning_rate: float, gradient_accumulation_steps: int, run_name: str):
    use_bf16 = cuda_supports_bf16()
    # On pre-Ampere GPUs (for example Tesla T4), keep the model in float16
    # but disable Trainer AMP so GradScaler never touches BF16 gradients
    # created by some 4-bit kernels.
    use_trainer_amp = use_bf16
    kwargs = dict(
        output_dir=output_dir,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=gradient_accumulation_steps,
        warmup_steps=50,
        max_steps=800,
        learning_rate=learning_rate,
        logging_steps=10,
        save_steps=200,
        eval_steps=100,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=3407,
        report_to="wandb" if WANDB_API_KEY else "none",
        run_name=run_name,
        fp16=use_trainer_amp and not use_bf16,
        bf16=use_bf16,
        load_best_model_at_end=False,
        # Disable grad-clip on non-BF16 GPUs (T4 etc.) to avoid
        # GradScaler.unscale_() NotImplementedError on BF16 bnb tensors.
        max_grad_norm=safe_max_grad_norm(),
    )

    try:
        from trl import SFTConfig
        has_sft_config = True
    except ImportError:
        has_sft_config = False

    ArgsClass = SFTConfig if has_sft_config else TrainingArguments

    params = inspect.signature(ArgsClass.__init__).parameters
    if "evaluation_strategy" in params:
        kwargs["evaluation_strategy"] = "steps"
    elif "eval_strategy" in params:
        kwargs["eval_strategy"] = "steps"

    if has_sft_config:
        kwargs["dataset_text_field"] = "text"
        kwargs["max_seq_length"] = None
        kwargs["max_length"] = None
        kwargs["dataset_num_proc"] = 2
        kwargs["packing"] = False
        kwargs["padding_free"] = False

    args = ArgsClass(**kwargs)
    if torch.cuda.is_available() and not cuda_supports_bf16():
        args.bf16 = False
        args.fp16 = False
    print("Mixed precision:", {"fp16": args.fp16, "bf16": args.bf16})
    print("max_grad_norm:", args.max_grad_norm)
    assert args.max_steps >= 800
    assert not (args.fp16 and args.bf16)
    return args


def build_model_and_tokenizer(lora_r: int, lora_alpha: int):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=max_seq_length,
        dtype=dtype,
        load_in_4bit=load_in_4bit,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_r,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=lora_alpha,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        use_rslora=False,
        loftq_config=None,
    )

    # Casts LoRA params + bnb Linear4bit compute_dtype to FP16 on non-BF16 GPUs.
    model = patch_model_for_fp16(model)

    return model, tokenizer


def sanitize_training_args_for_sft(training_args):
    unsupported_keys = {"push_to_hub_token"}
    original_to_dict = training_args.to_dict

    def cleaned_to_dict():
        data = original_to_dict()
        for key in unsupported_keys:
            data.pop(key, None)
        data["max_length"] = None
        data["max_seq_length"] = None
        if "padding_free" in data:
            data["padding_free"] = False
        return data

    training_args.to_dict = cleaned_to_dict
    return training_args


def build_trainer(model, tokenizer, training_args):
    training_args = sanitize_training_args_for_sft(training_args)
    training_args.max_length = None
    training_args.max_seq_length = None
    if hasattr(training_args, "padding_free"):
        training_args.padding_free = False
    
    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )

    params = inspect.signature(SFTTrainer.__init__).parameters
    
    # Backwards compatibility for TRL < 0.12
    if "dataset_text_field" in params:
        trainer_kwargs["dataset_text_field"] = "text"
        trainer_kwargs["max_seq_length"] = None
        if "max_length" in params:
            trainer_kwargs["max_length"] = None
        trainer_kwargs["dataset_num_proc"] = 2
        trainer_kwargs["packing"] = False
        if "padding_free" in params:
            trainer_kwargs["padding_free"] = False

    if "processing_class" in params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in params:
        trainer_kwargs["tokenizer"] = tokenizer

    return SFTTrainer(**trainer_kwargs)
""")

    # ── cell: experiment 1 ─────────────────────────────────────────────────
    exp1_cell = _code_cell("""\
set_seed(3407)

model_exp1, tokenizer_exp1 = build_model_and_tokenizer(lora_r=16, lora_alpha=16)
args_exp1 = build_training_args(
    output_dir="outputs/ft-exp-1",
    learning_rate=2e-4,
    gradient_accumulation_steps=4,
    run_name="ft-exp-1-lr2e-4-r16",
)

trainer_exp1 = build_trainer(model_exp1, tokenizer_exp1, args_exp1)
trainer_stats_exp1 = trainer_exp1.train()
log_history_exp1 = pd.DataFrame(trainer_exp1.state.log_history)
log_history_exp1.tail()
""")

    # ── cell: experiment 2 ─────────────────────────────────────────────────
    exp2_cell = _code_cell("""\
import gc
del model_exp1
gc.collect()
torch.cuda.empty_cache()

model_exp2, tokenizer_exp2 = build_model_and_tokenizer(lora_r=32, lora_alpha=16)
args_exp2 = build_training_args(
    output_dir="outputs/ft-exp-2",
    learning_rate=1e-4,
    gradient_accumulation_steps=8,
    run_name="ft-exp-2-lr1e-4-r32",
)

trainer_exp2 = build_trainer(model_exp2, tokenizer_exp2, args_exp2)
trainer_stats_exp2 = trainer_exp2.train()
log_history_exp2 = pd.DataFrame(trainer_exp2.state.log_history)
log_history_exp2.tail()
""")

    # ── cell: comparison ───────────────────────────────────────────────────
    compare_cell = _code_cell("""\
def last_metric(df: pd.DataFrame, column_name: str):
    if column_name not in df.columns:
        return None
    series = df[column_name].dropna()
    return None if series.empty else float(series.iloc[-1])


comparison = pd.DataFrame([
    {
        "experiment": "exp1",
        "learning_rate": 2e-4,
        "lora_r": 16,
        "gradient_accumulation_steps": 4,
        "train_loss_last": last_metric(log_history_exp1, "loss"),
        "eval_loss_last": last_metric(log_history_exp1, "eval_loss"),
        "max_steps": args_exp1.max_steps,
    },
    {
        "experiment": "exp2",
        "learning_rate": 1e-4,
        "lora_r": 32,
        "gradient_accumulation_steps": 8,
        "train_loss_last": last_metric(log_history_exp2, "loss"),
        "eval_loss_last": last_metric(log_history_exp2, "eval_loss"),
        "max_steps": args_exp2.max_steps,
    },
])

comparison
""")

    # ── cell: select best ─────────────────────────────────────────────────
    select_cell = _code_cell("""\
eval1 = last_metric(log_history_exp1, "eval_loss")
eval2 = last_metric(log_history_exp2, "eval_loss")

if eval1 is not None and eval2 is not None and eval1 <= eval2:
    selected_trainer = trainer_exp1
    selected_tokenizer = tokenizer_exp1
    selected_experiment = "exp1"
else:
    selected_trainer = trainer_exp2
    selected_tokenizer = tokenizer_exp2
    selected_experiment = "exp2"

print("Selected experiment:", selected_experiment)
""")

    # ── cell: push to hub ─────────────────────────────────────────────────
    push_cell = _code_cell("""\
selected_trainer.model.push_to_hub_merged(
    HF_MODEL_REPO,
    selected_tokenizer,
    save_method="merged_16bit",
    token=HF_TOKEN,
)

Path("link_huggingface.txt").write_text(
    f"https://huggingface.co/{HF_MODEL_REPO}\\n",
    encoding="utf-8",
)

print("Model pushed to:", f"https://huggingface.co/{HF_MODEL_REPO}")
""")

    # ── cell: inference test ───────────────────────────────────────────────
    infer_cell = _code_cell("""\
from transformers import TextStreamer

FastLanguageModel.for_inference(selected_trainer.model)

prompt = "Jelaskan secara singkat apa itu hak pekerja dalam konteks hukum ketenagakerjaan."
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": prompt},
]

chat_prompt = selected_tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

inputs = selected_tokenizer(chat_prompt, return_tensors="pt").to(selected_trainer.model.device)
streamer = TextStreamer(selected_tokenizer)

_ = selected_trainer.model.generate(
    **inputs,
    max_new_tokens=256,
    temperature=0.2,
    top_p=0.9,
    repetition_penalty=1.1,
    streamer=streamer,
)
""")

    cells = [
        _md_cell(f"# Fine-tuning Submission PGABL\n\nNama: `{STUDENT_NAME}`"),
        INSTALL_CELL_FT,
        _code_cell("from __future__ import annotations\n" + helpers_src),
        _md_cell("## Setup & Credentials\n\nAdd `HF_TOKEN`, `WANDB_API_KEY`, `HF_MODEL_REPO` in the Colab **Secrets** panel (🔑)."),
        _secrets_cell_ft(),
        _md_cell("## Dataset"),
        dataset_cell,
        _md_cell("## Dataset Formatting Preview"),
        preview_cell,
        _md_cell("## Train / Eval Split"),
        split_cell,
        _md_cell("## Trainer Setup"),
        builders_cell,
        _md_cell("## Analisis Eksperimen"),
        _md_cell("### Experiment 1 — lr=2e-4, r=16"),
        exp1_cell,
        _md_cell("### Experiment 2 — lr=1e-4, r=32"),
        exp2_cell,
        _md_cell("### Comparison"),
        compare_cell,
        _md_cell("### Select Best Model"),
        select_cell,
        _md_cell("## Push to HuggingFace Hub"),
        push_cell,
        _md_cell("## Inference Test"),
        infer_cell,
    ]

    return _notebook(cells)


# ---------------------------------------------------------------------------
# Build GRPO notebook
# ---------------------------------------------------------------------------

def build_grpo_notebook() -> dict:
    helpers_src = "\n\n".join([
        "# ── utils.py ─────────────────────────────────────────────────────────────",
        INLINE_UTILS,
        "# ── dataset_formatting.py ────────────────────────────────────────────────",
        INLINE_DATASET_FORMATTING,
        "# ── rag_generator.py (read_model_repo_from_file) ─────────────────────────",
        INLINE_RAG_GENERATOR,
    ])

    cells = [
        _md_cell(f"# GRPO Submission PGABL\n\nNama: `{STUDENT_NAME}`"),
        INSTALL_CELL_GRPO,
        _code_cell("from __future__ import annotations\n\n" + helpers_src),
        _md_cell("## Setup & Credentials\n\nAdd `HF_TOKEN`, `WANDB_API_KEY`, `HF_MODEL_REPO`, `HF_GRPO_REPO` in the Colab **Secrets** panel (🔑)."),
        _secrets_cell_grpo(),
        _md_cell("## Load Fine-tuned Model"),
        _code_cell("""\
import re

MODEL_REPO = read_model_repo_from_file("link_huggingface.txt") if Path("link_huggingface.txt").exists() else HF_MODEL_REPO

if MODEL_REPO.startswith("https://huggingface.co/"):
    MODEL_REPO = MODEL_REPO.replace("https://huggingface.co/", "").strip("/")

assert MODEL_REPO

max_seq_length = 2048

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_REPO,
    max_seq_length=max_seq_length,
    dtype=torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()) else (torch.float16 if torch.cuda.is_available() else None),
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)

print("Loaded fine-tuned model for GRPO:", MODEL_REPO)
"""),
        _md_cell("## Dataset"),
        _code_cell("""\
dataset = load_dataset("Ichsan2895/alpaca-gpt4-indonesian", split="train")
mini_dataset = dataset.select(range(min(1000, len(dataset))))


def prepare_grpo_row(row):
    normalized = normalize_alpaca_row(row)
    prompt = normalized["instruction"]
    if normalized["input"]:
        prompt += "\\n\\n" + normalized["input"]

    prompt = (
        "Jawab dalam bahasa Indonesia. Gunakan format <think>...</think> "
        "untuk reasoning singkat, lalu jawaban final.\\n\\n"
        f"Pertanyaan:\\n{prompt}"
    )

    return {
        "prompt": prompt,
        "solution": normalized["output"],
    }


grpo_dataset = mini_dataset.map(prepare_grpo_row)
print(grpo_dataset)
print(grpo_dataset[0])
"""),
        _md_cell("## Reward Functions"),
        _code_cell("""\
from rouge_score import rouge_scorer


def normalize_completion(completion):
    if isinstance(completion, list):
        if completion and isinstance(completion[0], dict):
            return str(completion[0].get("content", ""))
        return str(completion[0]) if completion else ""
    return str(completion)


def extract_think_block(text: str) -> str:
    match = re.search(r"<think>(.*?)(</think>|$)", text, flags=re.DOTALL)
    return match.group(1).strip() if match else ""


def final_answer_only(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def format_reward_func(completions, **kwargs):
    rewards = []
    for completion in completions:
        text = normalize_completion(completion).strip()
        reward = 0.0

        if text.startswith("<think>"):
            reward += 0.2
        if "</think>" in text:
            reward += 0.3
        if re.match(r"^<think>.*?</think>\\s*.+$", text, flags=re.DOTALL):
            reward = 1.0
        if text.count("<think>") > 1 or text.count("</think>") > 1:
            reward -= 0.5

        rewards.append(reward)
    return rewards


def reasoning_length_reward(completions, **kwargs):
    rewards = []
    for completion in completions:
        text = normalize_completion(completion)
        thought = extract_think_block(text)

        if not thought:
            rewards.append(0.0)
        elif len(thought) < 50:
            rewards.append(0.2)
        elif len(thought) < 200:
            rewards.append(0.5)
        else:
            rewards.append(1.0)

    return rewards


rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)


def correctness_reward(completions, solution=None, **kwargs):
    references = solution if isinstance(solution, list) else [solution] * len(completions)
    rewards = []

    for completion, reference in zip(completions, references):
        text = normalize_completion(completion)
        answer = final_answer_only(text).lower()
        reference_text = str(reference or "").lower()

        if not reference_text:
            rewards.append(0.0)
            continue

        if reference_text[:80] in answer or answer[:80] in reference_text:
            rewards.append(1.0)
            continue

        score = rouge.score(reference_text, answer)["rougeL"].fmeasure
        rewards.append(1.0 if score >= 0.35 else float(score))

    return rewards


def language_reward_func(completions, **kwargs):
    english_markers = {
        "the", "and", "is", "are", "you", "your", "this", "that",
        "because", "therefore", "legal", "employee", "company"
    }

    rewards = []
    for completion in completions:
        text = normalize_completion(completion)
        answer = final_answer_only(text).lower()
        tokens = re.findall(r"[a-zA-Z]+", answer)

        if not tokens:
            rewards.append(0.0)
            continue

        english_hits = sum(1 for token in tokens if token in english_markers)
        ratio = english_hits / max(len(tokens), 1)
        rewards.append(-0.5 if ratio > 0.15 else 1.0)

    return rewards


# Sanity check
sample_output = (
    "<think>User adalah staf admin non-manajerial dan konteks membahas kompensasi lembur. "
    "Pekerjaan yang melebihi waktu kerja normal perlu dicek terhadap aturan upah lembur.</think> "
    "Ya, Anda berhak atas kompensasi lembur apabila memenuhi ketentuan waktu kerja lembur."
)

print("format_reward_func:", format_reward_func([sample_output]))
print("reasoning_length_reward:", reasoning_length_reward([sample_output]))
print("correctness_reward:", correctness_reward([sample_output], solution=["berhak atas kompensasi lembur"]))
print("language_reward_func:", language_reward_func([sample_output]))
"""),
        _md_cell("## GRPO Training"),
        _code_cell("""\


def cuda_supports_bf16() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 8 and torch.cuda.is_bf16_supported()


use_bf16 = cuda_supports_bf16()
grpo_config_kwargs = dict(
    output_dir="outputs/grpo-exp-1",
    learning_rate=5e-6,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    num_generations=2,
    max_prompt_length=512,
    max_completion_length=256,
    logging_steps=5,
    save_steps=50,
    max_steps=100,
    report_to="wandb" if WANDB_API_KEY else "none",
)

params = inspect.signature(GRPOConfig.__init__).parameters
if "fp16" in params:
    grpo_config_kwargs["fp16"] = not use_bf16
if "bf16" in params:
    grpo_config_kwargs["bf16"] = use_bf16

if "max_grad_norm" in params and not use_bf16:
    grpo_config_kwargs["max_grad_norm"] = 0.0

training_args = GRPOConfig(**grpo_config_kwargs)

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=[
        format_reward_func,
        reasoning_length_reward,
        correctness_reward,
        language_reward_func,
    ],
    args=training_args,
    train_dataset=grpo_dataset,
)

trainer.train()
"""),
        _md_cell("## Push GRPO Model"),
        _code_cell("""\
model.push_to_hub_merged(
    HF_GRPO_REPO,
    tokenizer,
    save_method="merged_16bit",
    token=HF_TOKEN,
)

print("GRPO model pushed to:", f"https://huggingface.co/{HF_GRPO_REPO}")
"""),
        _md_cell("## Inference Test"),
        _code_cell("""\
FastLanguageModel.for_inference(model)

prompt = "Saya staf admin, kemarin lembur 3 jam untuk beresin laporan. Apakah saya berhak dapat uang lembur?"
messages = [
    {
        "role": "system",
        "content": "Jawab dalam bahasa Indonesia. Tampilkan reasoning dalam format <think>...</think>, lalu jawaban final.",
    },
    {"role": "user", "content": prompt},
]

chat_prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

inputs = tokenizer(chat_prompt, return_tensors="pt").to(model.device)

outputs = model.generate(
    **inputs,
    max_new_tokens=384,
    temperature=0.2,
    top_p=0.9,
    repetition_penalty=1.1,
    pad_token_id=tokenizer.eos_token_id,
)

print(tokenizer.decode(outputs[0], skip_special_tokens=False))
"""),
    ]

    return _notebook(cells)


# ---------------------------------------------------------------------------
# Build RAG notebook
# ---------------------------------------------------------------------------

def build_rag_notebook() -> dict:
    helpers_src = "\n\n".join([
        "# ── utils.py ─────────────────────────────────────────────────────────────",
        INLINE_UTILS,
        "# ── rag_generator.py ─────────────────────────────────────────────────────",
        INLINE_RAG_GENERATOR,
        "# ── rag_loader.py ────────────────────────────────────────────────────────",
        INLINE_RAG_LOADER,
        "# ── rag_retriever.py ─────────────────────────────────────────────────────",
        INLINE_RAG_RETRIEVER,
        "# ── rag_interface.py ─────────────────────────────────────────────────────",
        INLINE_RAG_INTERFACE,
    ])

    cells = [
        _md_cell(f"# RAG Submission PGABL\n\nNama: `{STUDENT_NAME}`"),
        INSTALL_CELL_RAG,
        _code_cell("from __future__ import annotations\n\n" + helpers_src),
        _md_cell("## Setup & Credentials\n\nAdd `HF_TOKEN`, `HF_MODEL_REPO` (and optionally `HF_GRPO_REPO`) in the Colab **Secrets** panel (🔑)."),
        _secrets_cell_rag(),
        _md_cell("## Upload PDF Documents\n\nUpload the 4 legal PDFs via the **Files** panel (📁 → upload to `/content/rag_pdfs/`)."),
        PDF_UPLOAD_CELL,
        _md_cell("## Load and Chunk PDFs"),
        _code_cell("""\
raw_documents = load_legal_pdfs(PDF_DIR)

print("Jumlah halaman/dokumen mentah:", len(raw_documents))
print("Metadata contoh:")
safe_json_print(raw_documents[0].metadata)
"""),
        _md_cell("## Build Parent-Child Chunks"),
        _code_cell("""\
from pathlib import Path

parent_docs, child_docs, parent_lookup = build_parent_child_chunks(
    raw_documents,
    parent_chunk_size=PARENT_CHUNK_SIZE,
    parent_chunk_overlap=PARENT_CHUNK_OVERLAP,
    child_chunk_size=CHILD_CHUNK_SIZE,
    child_chunk_overlap=CHILD_CHUNK_OVERLAP,
)

print("Parent docs:", len(parent_docs))
print("Child docs:", len(child_docs))

serialize_parent_lookup(parent_lookup, "/content/data/parent_lookup.json")
"""),
        _md_cell("## Build Retriever (FAISS + BM25)"),
        _code_cell("""\
embedding_model_name = "intfloat/multilingual-e5-small"
embedding_model = build_embedding_model(embedding_model_name)

vectorstore = build_faiss_vectorstore(child_docs, embedding_model)
save_faiss_vectorstore(vectorstore, "/content/data/faiss_index")

bm25_retriever = build_bm25_retriever(child_docs, k=K_INITIAL)
ensemble_retriever = build_ensemble_retriever(
    vectorstore,
    child_docs,
    semantic_weight=SEMANTIC_WEIGHT,
    bm25_weight=BM25_WEIGHT,
    k_initial=max(K_INITIAL, 5),
)

print("Embedding model:", embedding_model_name)
print("BM25 k:", bm25_retriever.k)
print("Ensemble weights:", SEMANTIC_WEIGHT, BM25_WEIGHT)
"""),
        _md_cell("## Load Generation Model"),
        _code_cell("""\


def load_causal_lm(repo_id: str):
    tokenizer = AutoTokenizer.from_pretrained(repo_id, token=HF_TOKEN, trust_remote_code=True)

    if torch.cuda.is_available():
        compute_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=compute_dtype
        )
        model = AutoModelForCausalLM.from_pretrained(
            repo_id,
            token=HF_TOKEN,
            trust_remote_code=True,
            device_map="auto",
            quantization_config=quantization_config,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            repo_id,
            token=HF_TOKEN,
            trust_remote_code=True,
            device_map="auto",
            torch_dtype=torch.float32,
        )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()
    return tokenizer, model


tokenizer, model = load_causal_lm(MODEL_REPO)
print("Fine-tuned generation model loaded:", MODEL_REPO)
"""),
        _md_cell("## RAG Pipeline"),
        _code_cell("""\
def generate_text(prompt: str, max_new_tokens: int = 512) -> str:
    encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(
            **encoded,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            max_new_tokens=max_new_tokens,
            repetition_penalty=REPETITION_PENALTY,
            pad_token_id=tokenizer.eos_token_id,
        )

    decoded = tokenizer.decode(output[0], skip_special_tokens=True)
    if "assistant\n" in decoded:
        return decoded.split("assistant\n")[-1].strip()
    return decoded[len(prompt):].strip() if decoded.startswith(prompt) else decoded.strip()


def answer_from_docs(question: str, docs: list) -> str:
    if not docs:
        return "Berdasarkan dokumen yang tersedia, saya belum menemukan dasar yang cukup untuk menjawab secara pasti."

    prompt = build_rag_prompt(question=question, context_docs=docs)
    answer = generate_text(prompt, max_new_tokens=MAX_NEW_TOKENS)

    return f"{answer}\\n\\n{format_citations(docs)}"
"""),
        _md_cell("## HyDE + Reranker"),
        _code_cell("""\
from sentence_transformers import CrossEncoder

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
reranker = CrossEncoder(RERANKER_MODEL)
RERANK_TOP_K = 3
RERANK_THRESHOLD = 0.35


def generate_hyde_queries(question: str, n: int = 2) -> list[str]:
    prompt = (
        f"Buat {n} jawaban hipotetis berbahasa Indonesia untuk membantu pencarian dokumen hukum.\\n"
        "Jawaban ini bukan jawaban final. Buat ringkas, legal-oriented, dan relevan.\\n\\n"
        f"Pertanyaan:\\n{question}\\n\\n"
        "Jawaban hipotetis:\\n1."
    ).strip()

    raw = generate_text(prompt, max_new_tokens=384)
    lines = []

    for line in raw.splitlines():
        cleaned = line.strip(" -0123456789.").strip()
        if len(cleaned) >= 30:
            lines.append(cleaned)

    if len(lines) < n:
        lines = [raw.strip()]

    while len(lines) < n:
        lines.append(f"Ketentuan hukum yang relevan dengan pertanyaan: {question}")

    return lines[:n]


def retrieve_with_hyde(question: str, k: int = 8):
    queries = [question] + generate_hyde_queries(question, n=2)

    print("HyDE outputs:")
    for i, q in enumerate(queries[1:], start=1):
        print(f"{i}. {q}")

    seen = {}
    for q in queries:
        hits = retrieve_parent_contexts(
            query=q,
            ensemble_retriever=ensemble_retriever,
            parent_lookup=parent_lookup,
            k_initial=k,
        )
        for doc in hits:
            parent_id = doc.metadata["parent_id"]
            seen[parent_id] = doc

    return list(seen.values())


def rerank_docs(question: str, docs: list, top_k: int = 3):
    if not docs:
        return [], 0.0

    pairs = [(question, doc.page_content[:2500]) for doc in docs]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(scores, docs), key=lambda item: float(item[0]), reverse=True)
    top = []

    for score, doc in ranked[:top_k]:
        doc.metadata["rerank_score"] = float(score)
        top.append(doc)

    top1_score = float(ranked[0][0])
    return top, top1_score
"""),
        _md_cell("## Web Fallback (DuckDuckGo)"),
        _code_cell("""\
from duckduckgo_search import DDGS


def duckduckgo_search_context(question: str, max_results: int = 3) -> str:
    results = []
    with DDGS() as ddgs:
        for item in ddgs.text(question, region="id-id", safesearch="moderate", max_results=max_results):
            results.append(item)

    if not results:
        return "Tidak ada hasil web yang ditemukan."

    blocks = []
    for i, item in enumerate(results, start=1):
        blocks.append(
            f"[Web {i}] {item.get('title', 'Tanpa judul')}\\n"
            f"{item.get('body', '')}\\n"
            f"URL: {item.get('href', '')}"
        )
    return "\\n\\n".join(blocks)


def answer_with_web_fallback(question: str, top1_score: float) -> str:
    web_context = duckduckgo_search_context(question, max_results=3)
    prompt = (
        "Kamu adalah asisten legal berbahasa Indonesia.\\n"
        f"Dokumen lokal tidak cukup relevan karena reranker score Top-1 = {top1_score:.4f}, di bawah threshold {RERANK_THRESHOLD}.\\n"
        "Gunakan konteks web berikut secara hati-hati.\\n"
        "Jangan klaim informasi web sebagai dokumen internal.\\n"
        "Sarankan verifikasi ke sumber hukum resmi.\\n\\n"
        f"Konteks web:\\n{web_context}\\n\\n"
        f"Pertanyaan:\\n{question}\\n\\n"
        "Jawaban:"
    ).strip()
    answer = generate_text(prompt, max_new_tokens=512)
    return (
        f"{answer}\\n\\n"
        f"Catatan: Jawaban ini memakai pencarian web karena skor relevansi dokumen lokal "
        f"{top1_score:.4f} < {RERANK_THRESHOLD}."
    )
"""),
        _md_cell("## Q&A Pipeline Test"),
        _code_cell("""\
def answer_question(question: str) -> str:
    candidate_docs = retrieve_with_hyde(question, k=8)
    reranked_docs, top1_score = rerank_docs(question, candidate_docs, top_k=RERANK_TOP_K)

    print("Top-1 reranker score:", top1_score)

    if top1_score < RERANK_THRESHOLD:
        return answer_with_web_fallback(question, top1_score)

    answer = answer_from_docs(question, reranked_docs)
    return f"{answer}\\n\\nTop-1 reranker score: {top1_score:.4f}"


test_questions = [
    "Apa saja hak pekerja terkait lembur?",
    "Saya staf admin, kemarin lembur 3 jam untuk beresin laporan. Apakah saya berhak dapat uang lembur?",
    "Apa syarat mendirikan restoran di Mars?",
]

for q in test_questions:
    print("=" * 80)
    print("QUESTION:", q)
    print(answer_question(q))
"""),
        _md_cell("## Gradio Interface"),
        _code_cell("""\
demo = build_gradio_interface(answer_question)
demo.launch(debug=True, share=False)
"""),
    ]

    return _notebook(cells)


# ---------------------------------------------------------------------------
# Notebook wrapper
# ---------------------------------------------------------------------------

def _notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ft_nb   = build_finetuning_notebook()
    grpo_nb = build_grpo_notebook()
    rag_nb  = build_rag_notebook()

    ft_name   = f"Fine-tuning_submission_PGABL_{STUDENT_NAME}.ipynb"
    grpo_name = f"GRPO_submission_PGABL_{STUDENT_NAME}.ipynb"
    rag_name  = f"RAG_submission_PGABL_{STUDENT_NAME}.ipynb"

    notebooks = [
        (ft_name,   ft_nb),
        (grpo_name, grpo_nb),
        (rag_name,  rag_nb),
    ]

    # Write .ipynb files to project root (upload directly to Colab or include in zip)
    print("Writing notebooks...")
    for name, nb in notebooks:
        dest = ROOT / name
        dest.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"  {dest}")

    # Build submission zip
    OUT_ZIP.unlink(missing_ok=True)
    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, nb in notebooks:
            zf.writestr(name, json.dumps(nb, indent=1, ensure_ascii=False))
        zf.write(ROOT / "link_huggingface.txt", "link_huggingface.txt")
        zf.write(ROOT / "requirements.txt",     "requirements.txt")

    print(f"\nCreated: {OUT_ZIP}")
    with zipfile.ZipFile(OUT_ZIP) as zf:
        for name in zf.namelist():
            info = zf.getinfo(name)
            print(f"  {name:70s}  {info.file_size:>8,} bytes")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

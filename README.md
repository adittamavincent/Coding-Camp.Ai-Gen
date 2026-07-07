# PGABL Legal RAG

## Files

- `Fine-tuning_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb`
- `RAG_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb`
- `GRPO_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb`
- `link_huggingface.txt`
- `requirements.txt`
- `.env.example`
- `data/`
- `src/`
- `scripts/`

## Assets

- Dataset: `Ichsan2895/alpaca-gpt4-indonesian`
- Base model: `unsloth/Qwen2.5-1.5B-bnb-4bit`
- RAG documents: `data/rag_pdfs/*.pdf`

## Colab

Colab sessions are isolated. Opening a single `.ipynb` from GitHub does not automatically place the full repository beside the notebook. Each notebook setup cell checks its required files and clones this repository into `/content/Coding-Camp.Ai-Gen` when the files are missing.

```python
!git clone https://github.com/adittamavincent/Coding-Camp.Ai-Gen.git
%cd Coding-Camp.Ai-Gen
```

Run order:

1. `Fine-tuning_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb`
2. `RAG_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb`
3. `GRPO_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb`

## Required Files Per Notebook

### Fine-tuning

```text
Fine-tuning_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb
requirements.txt
link_huggingface.txt
.env.example
src/
  config.py
  dataset_formatting.py
  trainer_compat.py
  utils.py
```

### RAG

```text
RAG_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb
requirements.txt
link_huggingface.txt
.env.example
data/
  rag_pdfs/
    PP Nomor 35 Tahun 2021.pdf
    PP Nomor 5 Tahun 2021.pdf
    PP Nomor 51 Tahun 2023.pdf
    UU Nomor 6 Tahun 2023.pdf
  processed/
    .gitkeep
src/
  config.py
  rag_generator.py
  rag_interface.py
  rag_loader.py
  rag_retriever.py
  utils.py
```

### GRPO

```text
GRPO_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb
requirements.txt
link_huggingface.txt
.env.example
src/
  config.py
  dataset_formatting.py
  rag_generator.py
  utils.py
```

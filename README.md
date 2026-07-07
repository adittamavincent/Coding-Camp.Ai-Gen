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

Colab sessions are isolated. The project provides dedicated Drive folders so each notebook can run with only the files it needs.

Build the Drive folders:

```bash
python3 scripts/build_colab_drive_folders.py
```

Upload the folders from `colab_drive_folders/` to Google Drive under `MyDrive/Colab Notebooks/`:

```text
MyDrive/
  Colab Notebooks/
    PGABL_Fine_tuning_Vincent_Nuridzati_Adittama/
    PGABL_RAG_Vincent_Nuridzati_Adittama/
    PGABL_GRPO_Vincent_Nuridzati_Adittama/
```

Open the notebook from its matching Drive folder. The setup cell mounts Drive, finds the matching folder, validates the local files, and points all paths to that folder.

The full repository flow also works:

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
PGABL_Fine_tuning_Vincent_Nuridzati_Adittama/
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
PGABL_RAG_Vincent_Nuridzati_Adittama/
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
PGABL_GRPO_Vincent_Nuridzati_Adittama/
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

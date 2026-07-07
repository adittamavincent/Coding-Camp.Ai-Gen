# Colab File Structure

Each notebook expects this repository structure at runtime.

## Fine-tuning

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

## RAG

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

## GRPO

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

When a notebook is opened directly from GitHub in Colab and the files above are not present, the setup cell clones the repository into `/content/Coding-Camp.Ai-Gen`.

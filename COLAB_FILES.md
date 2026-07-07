# Colab File Structure

Each notebook has a dedicated Drive folder. Build the folders with:

```bash
python3 scripts/build_colab_drive_folders.py
```

Upload the generated folders from `colab_drive_folders/` to `MyDrive/Colab Notebooks/`.

## Fine-tuning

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

## RAG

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

## GRPO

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

Each notebook setup cell mounts Drive and checks only these direct locations:

```text
MyDrive/Colab Notebooks/<folder-name>
MyDrive/<folder-name>
```

If the Drive folder is not found, the setup cell falls back to cloning `/content/Coding-Camp.Ai-Gen`.

# Submission

Each notebook is **fully self-contained** — all helper code is inlined.
No Google Drive folder, no `src/` imports required.

## Build

```bash
python3 scripts/build_submission.py
```

This writes:

| Output | Purpose |
|---|---|
| `Fine-tuning_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb` | Upload directly to Colab |
| `GRPO_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb` | Upload directly to Colab |
| `RAG_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb` | Upload directly to Colab |
| `PGABL_Vincent_Nuridzati_Adittama.zip` | Submit as-is (flat structure) |

## Zip structure

```
PGABL_Vincent_Nuridzati_Adittama.zip
├── Fine-tuning_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb
├── GRPO_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb
├── RAG_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb
├── link_huggingface.txt
└── requirements.txt
```

## In Colab

1. Open the notebook → **Runtime → Run all**
2. Add secrets via the 🔑 panel: `HF_TOKEN`, `WANDB_API_KEY`, `HF_MODEL_REPO`
3. For the RAG notebook: upload your 4 PDF files via the 📁 Files panel to `/content/rag_pdfs/`

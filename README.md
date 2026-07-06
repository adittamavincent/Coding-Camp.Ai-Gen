# PGABL Legal RAG

## Files

- `Fine-tuning_submission_PGABL_TODO_USER_INPUT_Nama-siswa.ipynb`
- `RAG_submission_PGABL_TODO_USER_INPUT_Nama-siswa.ipynb`
- `GRPO_submission_PGABL_TODO_USER_INPUT_Nama-siswa.ipynb`
- `src/`
- `scripts/`
- `data/`
- `requirements.txt`
- `.env.example`
- `link_huggingface.txt`

## Models And Data

- Dataset: `Ichsan2895/alpaca-gpt4-indonesian`
- Base model: `unsloth/Qwen2.5-1.5B-bnb-4bit`
- RAG docs: `data/rag_pdfs/*.pdf`

## Package

```bash
python3 scripts/validate_submission.py
python3 scripts/package_submission.py --student-name "Nama-siswa"
```

Output:
- `dist/PGABL_Nama-siswa/`
- `dist/PGABL_Nama-siswa.zip`

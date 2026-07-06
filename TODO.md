# TODO Submission PGABL

Status legend:
- `DONE`: file/logic sudah diimplementasikan.
- `PARTIAL`: implementasi ada, tetapi validasi akhir butuh resource eksternal.
- `BLOCKED`: tidak bisa dituntaskan tanpa input user/resource eksternal.

## Audit

- [x] Struktur repo dibuat.
- [x] `.env.example` dibuat.
- [x] `requirements.txt` dibuat.
- [x] Notebook fine-tuning dibuat.
- [x] Notebook RAG dibuat.
- [x] Notebook GRPO opsional dibuat.
- [x] Helper modules `src/` dibuat.
- [x] README dibuat.
- [x] Validator submission dibuat.
- [x] Script packaging ZIP submission dibuat.

## Fine-Tuning

- [x] Load dataset `Ichsan2895/alpaca-gpt4-indonesian` di notebook.
- [x] Inspect kolom dataset.
- [x] Normalisasi schema Alpaca dengan fallback `instruction/input/output`.
- [x] Mapping dataset memakai `datasets.map()` ke kolom `text`.
- [x] Preview satu row mentah dan satu row hasil mapping lengkap special token/chat template.
- [x] Load model Unsloth QLoRA 4-bit.
- [x] Catatan double quantization 4-bit ditulis eksplisit.
- [x] LoRA adapters untuk attention + FFN dikonfigurasi.
- [x] `SFTTrainer` disiapkan untuk minimal 800 steps.
- [x] Dua eksperimen hyperparameter disiapkan.
- [x] Logging/eval/save steps aktif.
- [ ] Push model ke Hugging Face `merged_16bit`. `BLOCKED: butuh HF_TOKEN + GPU runtime + repo publik`
- [ ] Isi final `link_huggingface.txt`. `BLOCKED: butuh repo HF final`

## RAG

- [x] Validasi folder PDF dibuat.
- [x] Load seluruh 4 PDF dari `data/rag_pdfs/`.
- [x] Metadata enrichment dibuat.
- [x] Parent-child chunking dibuat.
- [x] Embedding open-source disiapkan.
- [x] Vector DB lokal FAISS disiapkan.
- [x] BM25 retriever disiapkan.
- [x] Ensemble retriever semantic + BM25 disiapkan.
- [x] Ambil minimal 5 dokumen awal sebelum seleksi parent.
- [x] Prompt RAG berisi `{context}` dan `{question}`.
- [x] Citation formatting dibuat.
- [x] Interface Gradio + input loop disiapkan.
- [ ] Uji dengan 4 PDF asli. `BLOCKED: butuh 4 PDF UU`
- [ ] Validasi jawaban final berbasis model fine-tuned sendiri. `BLOCKED: butuh repo HF hasil fine-tuning`

## Advanced

- [x] Flag `ENABLE_ADVANCED_RAG = False` disiapkan.
- [x] Placeholder HyDE eksplisit dibuat.
- [x] Placeholder reranker eksplisit dibuat.
- [x] Placeholder fallback DuckDuckGo eksplisit dibuat.
- [x] Notebook GRPO opsional dibuat.
- [ ] Training GRPO nyata. `BLOCKED: butuh GPU runtime`

## Finalisasi

- [x] Semua placeholder eksplisit memakai `TODO_USER_INPUT`.
- [x] Notebook dibuat Colab-ready dan executable.
- [x] File `scratch/` di-ignore pada repo submission.
- [ ] Notebook output terekam penuh. `BLOCKED: butuh run final di Colab`
- [x] Script packaging ZIP final dibuat.
- [ ] Paket zip final siap kirim. `PARTIAL: script ZIP sudah ada, tetapi isi final masih perlu output notebook + link HF final + 4 PDF valid`

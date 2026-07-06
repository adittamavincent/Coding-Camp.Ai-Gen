# Submission Proyek Akhir: Fine-tuned Chatbot Tim Legal Berbasis RAG

Repository ini adalah workspace submission lengkap untuk proyek akhir PGABL yang menggabungkan:
- fine-tuning Small Language Model memakai Unsloth + QLoRA + `SFTTrainer`,
- Retrieval-Augmented Generation memakai 4 PDF dokumen hukum,
- interface tanya jawab sederhana,
- struktur repo yang siap dipaketkan.

## Ringkasan Solusi

Arsitektur utama:
- Fine-tuning memakai dataset Hugging Face `Ichsan2895/alpaca-gpt4-indonesian`.
- Model dasar default memakai `unsloth/Qwen2.5-1.5B-bnb-4bit`.
- RAG memakai embedding open-source + FAISS lokal + BM25 ensemble retriever.
- Jawaban wajib menyertakan sitasi sumber dari dokumen PDF.
- Notebook disusun agar bisa dijalankan penuh di Google Colab GPU.

## Fitur

- Fine-tuning SLM dengan Unsloth + QLoRA.
- Dua eksperimen training dengan evaluasi/logging.
- RAG dengan validasi 4 PDF UU.
- Metadata enrichment, parent-child chunking, BM25 + semantic retrieval.
- Citation output.
- Interface `Gradio` dan input loop.
- Modul Advanced opsional untuk HyDE, reranker, fallback web, dan GRPO.

## Struktur Folder

```text
repo-root/
├── Fine-tuning_submission_PGABL_TODO_USER_INPUT_Nama-siswa.ipynb
├── GRPO_submission_PGABL_TODO_USER_INPUT_Nama-siswa.ipynb
├── RAG_submission_PGABL_TODO_USER_INPUT_Nama-siswa.ipynb
├── link_huggingface.txt
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── data/
│   ├── rag_pdfs/
│   ├── processed/
├── notebooks_src/
├── scripts/
├── src/
└── scratch/                    # lokal saja, tidak ikut ZIP submission
```

## Setup Google Colab

1. Upload folder ini ke Google Drive atau GitHub.
2. Buka notebook fine-tuning di Google Colab GPU.
3. Isi secret/environment:
   - `HF_TOKEN=TODO_USER_INPUT`
   - `WANDB_API_KEY=TODO_USER_INPUT` jika ingin logging W&B
   - `HF_MODEL_REPO=TODO_USER_INPUT/pgabl-legal-chatbot-ft`
4. Jalankan seluruh cell sampai model berhasil di-push ke Hugging Face.
5. Perbarui `link_huggingface.txt` dengan link public final.
6. Taruh 4 PDF UU di `data/rag_pdfs/`.
7. Buka notebook RAG, lalu jalankan semua cell.
8. Pastikan output notebook tersimpan sebelum zip submission.
9. Jalankan `python scripts/package_submission.py --student-name "Nama-siswa"` untuk membuat folder final + ZIP bersih.

## Setup Lokal

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
cp .env.example .env
python scripts/validate_submission.py
```

Catatan:
- Training final tidak direkomendasikan di laptop tanpa GPU CUDA.
- Jika environment lokal tidak mendukung, gunakan Colab GPU.

## Environment Variables

- `HF_TOKEN`: token Hugging Face untuk login dan push model.
- `WANDB_API_KEY`: token W&B opsional.
- `HF_MODEL_REPO`: repo publik hasil fine-tuning.
- `WANDB_PROJECT`: nama project W&B.
- `MODEL_NAME`: model dasar Unsloth.
- `RAG_PDF_DIR`: lokasi 4 PDF hukum.
- `VECTOR_DB_DIR`: lokasi penyimpanan FAISS.

## Cara Menjalankan Fine-Tuning

1. Buka `Fine-tuning_submission_PGABL_TODO_USER_INPUT_Nama-siswa.ipynb`.
2. Install dependencies.
3. Load dataset `Ichsan2895/alpaca-gpt4-indonesian`.
4. Jalankan normalisasi schema dan mapping chat template.
5. Jalankan Experiment 1 dan Experiment 2.
6. Pastikan `max_steps >= 800`.
7. Push model ke Hugging Face dengan `merged_16bit`.
8. Salin link repo public ke `link_huggingface.txt`.

## Cara Menjalankan RAG

1. Taruh tepat 4 PDF UU pada `data/rag_pdfs/`.
2. Buka `RAG_submission_PGABL_TODO_USER_INPUT_Nama-siswa.ipynb`.
3. Jalankan validasi PDF.
4. Build chunk parent-child, embedding, FAISS, dan BM25.
5. Load model fine-tuned sendiri dari `link_huggingface.txt` atau `HF_MODEL_REPO`.
6. Jalankan test case dan interface.

## Cara Push Model ke Hugging Face

Gunakan `HF_TOKEN` dari environment, bukan hardcode.

Notebook sudah menyiapkan sel untuk:
- `login(token=hf_token)`
- `model.push_to_hub_merged(..., save_method="merged_16bit", token=hf_token)`

Setelah sukses:
- repo harus public,
- simpan link final pada `link_huggingface.txt`.

## Packaging ZIP

1. Pastikan notebook fine-tuning dan notebook RAG sudah memiliki output tersimpan.
2. Pastikan `link_huggingface.txt` berisi link public final.
3. Pastikan `TODO.md` mencerminkan status aktual.
4. Jangan sertakan `.env`, cache, model besar, FAISS index besar, atau PDF yang tidak boleh didistribusikan.
5. Jalankan script packaging:

```bash
python scripts/package_submission.py --student-name "Nama-siswa"
```

6. Ambil hasil akhir dari folder `dist/`:
   - `dist/PGABL_Nama-siswa/`
   - `dist/PGABL_Nama-siswa.zip`
7. ZIP final tidak menyertakan `.git/`, `scratch/`, `.env`, cache, model besar, atau artefak lokal lain.

## Checklist Submission

- Dataset fine-tuning memakai `Ichsan2895/alpaca-gpt4-indonesian`.
- Notebook `.ipynb` tersedia dan executable.
- Fine-tuning memakai model supported Unsloth.
- Training final minimal 800 steps.
- RAG memakai seluruh 4 PDF UU.
- Jawaban menyertakan sitasi.
- Model hasil fine-tuning dipush ke Hugging Face.
- `link_huggingface.txt` terisi link public.
- ZIP final dibuat dari `scripts/package_submission.py`.

## Keamanan API Key

- Jangan commit `.env`.
- Jangan hardcode `HF_TOKEN` atau `WANDB_API_KEY`.
- Gunakan Colab Secrets atau environment variables.

## Troubleshooting OOM

- Turunkan `per_device_train_batch_size`.
- Naikkan `gradient_accumulation_steps`.
- Gunakan model default `unsloth/Qwen2.5-1.5B-bnb-4bit`.
- Matikan eksperimen tambahan saat debugging.
- Jalankan pada Colab GPU T4/L4 atau GPU yang lebih besar.

## Known Limitations

- Repo ini tidak menyertakan 4 PDF UU karena dokumen belum diberikan.
- Training/push final tidak dijalankan otomatis di environment lokal ini.
- `link_huggingface.txt` masih placeholder sampai user menjalankan fine-tuning final.
- Fitur Advanced RAG/GRPO disiapkan sebagai modul opsional agar Basic/Skilled tetap aman.

## Placeholder Wajib

Cari keyword `TODO_USER_INPUT` untuk semua input yang masih harus diisi user, termasuk:
- nama siswa,
- token,
- repo Hugging Face,
- 4 PDF UU,
- run final notebook di Colab GPU.

## Packaging Final

Untuk reviewer, kirim hasil dari `dist/`, bukan workspace mentah.

Perintah:

```bash
python scripts/validate_submission.py
python scripts/package_submission.py --student-name "Nama-siswa"
```

Hasil:
- folder final rename ke `PGABL_Nama-siswa`
- nama notebook ikut menyesuaikan
- `.git/` tidak ikut
- `scratch/` tidak ikut

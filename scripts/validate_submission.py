from __future__ import annotations

from pathlib import Path


REQUIRED_PATTERNS = [
    "Fine-tuning_submission_PGABL_*.ipynb",
    "RAG_submission_PGABL_*.ipynb",
    "GRPO_submission_PGABL_*.ipynb",
    "link_huggingface.txt",
    "requirements.txt",
    "README.md",
    ".env.example",
    ".gitignore",
    "TODO.md",
    "src/config.py",
    "src/dataset_formatting.py",
    "src/rag_loader.py",
    "src/rag_retriever.py",
    "src/rag_generator.py",
    "src/rag_interface.py",
    "src/utils.py",
]


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    print(f"Validasi submission di: {project_root}")
    missing = []
    for pattern in REQUIRED_PATTERNS:
        matches = sorted(project_root.glob(pattern))
        exists = bool(matches)
        detail = matches[0].name if matches else pattern
        print(f"[{'OK' if exists else 'NO'}] {detail}")
        if not exists:
            missing.append(pattern)

    pdf_dir = project_root / "data/rag_pdfs"
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if len(pdfs) >= 4:
        print(f"[OK] Jumlah PDF: {len(pdfs)}")
    else:
        print(f"[WARN] Jumlah PDF baru {len(pdfs)}. Butuh minimal 4 file.")

    link_path = project_root / "link_huggingface.txt"
    if link_path.exists():
        link_text = link_path.read_text(encoding="utf-8").strip()
        if not link_text:
            print("[WARN] link_huggingface.txt masih kosong.")
        elif not link_text.startswith("https://huggingface.co/"):
            print("[WARN] link_huggingface.txt belum valid.")
        else:
            print("[OK] link_huggingface.txt terisi.")

    todo_path = project_root / "TODO.md"
    if todo_path.exists():
        todo_text = todo_path.read_text(encoding="utf-8")
        print("[OK] TODO.md terbaca.")
        if "BLOCKED" in todo_text:
            print("[INFO] Masih ada item BLOCKED. Cek resource eksternal.")

    env_path = project_root / ".env"
    print(f"[{'WARN' if env_path.exists() else 'OK'}] File .env {'ada' if env_path.exists() else 'tidak ada di repo'}")

    if missing:
        print("\nValidasi gagal. File wajib hilang:")
        for item in missing:
            print(f"- {item}")
        return 1

    print("\nValidasi struktur selesai.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

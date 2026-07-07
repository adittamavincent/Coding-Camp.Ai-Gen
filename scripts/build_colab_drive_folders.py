from __future__ import annotations

import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "colab_drive_folders"
STUDENT_NAME = "Vincent_Nuridzati_Adittama"


FOLDERS = {
    f"PGABL_Fine_tuning_{STUDENT_NAME}": [
        "Fine-tuning_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb",
        "requirements.txt",
        "link_huggingface.txt",
        ".env.example",
        "src/__init__.py",
        "src/config.py",
        "src/dataset_formatting.py",
        "src/trainer_compat.py",
        "src/utils.py",
    ],
    f"PGABL_RAG_{STUDENT_NAME}": [
        "RAG_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb",
        "requirements.txt",
        "link_huggingface.txt",
        ".env.example",
        "data/processed/.gitkeep",
        "data/rag_pdfs/README.md",
        "data/rag_pdfs/PP Nomor 35 Tahun 2021.pdf",
        "data/rag_pdfs/PP Nomor 5 Tahun 2021.pdf",
        "data/rag_pdfs/PP Nomor 51 Tahun 2023.pdf",
        "data/rag_pdfs/UU Nomor 6 Tahun 2023.pdf",
        "src/__init__.py",
        "src/config.py",
        "src/rag_generator.py",
        "src/rag_interface.py",
        "src/rag_loader.py",
        "src/rag_retriever.py",
        "src/utils.py",
    ],
    f"PGABL_GRPO_{STUDENT_NAME}": [
        "GRPO_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb",
        "requirements.txt",
        "link_huggingface.txt",
        ".env.example",
        "src/__init__.py",
        "src/config.py",
        "src/dataset_formatting.py",
        "src/rag_generator.py",
        "src/utils.py",
    ],
}


def copy_file(relative_path: str, target_root: Path) -> None:
    source = ROOT / relative_path
    if not source.exists():
        raise FileNotFoundError(relative_path)
    target = target_root / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def write_folder_readme(folder_name: str, target_root: Path, files: list[str]) -> None:
    notebook = next(path for path in files if path.endswith(".ipynb"))
    lines = [
        f"# {folder_name}",
        "",
        "Open this notebook in Colab:",
        "",
        f"- `{notebook}`",
        "",
        "This folder contains all local files required by that notebook.",
        "",
        "Required files:",
        "",
    ]
    lines.extend(f"- `{path}`" for path in files)
    (target_root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)
    OUTPUT_ROOT.mkdir(parents=True)

    for folder_name, files in FOLDERS.items():
        target_root = OUTPUT_ROOT / folder_name
        for relative_path in files:
            copy_file(relative_path, target_root)
        write_folder_readme(folder_name, target_root, files)
        print(target_root)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DIST_DIR = ROOT / "dist"
SOURCE_NOTEBOOKS = {
    "Fine-tuning_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb": "Fine-tuning_submission_{folder_name}.ipynb",
    "RAG_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb": "RAG_submission_{folder_name}.ipynb",
    "GRPO_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb": "GRPO_submission_{folder_name}.ipynb",
}
COPY_FILES = [
    ".env.example",
    ".gitignore",
    "README.md",
    "TODO.md",
    "link_huggingface.txt",
    "requirements.txt",
]
COPY_DIRS = [
    "data",
    "notebooks_src",
    "scripts",
    "src",
]
EXCLUDED_NAMES = {
    ".git",
    ".env",
    ".DS_Store",
    "__pycache__",
    ".ipynb_checkpoints",
    "scratch",
    "dist",
    "outputs",
    "models",
    "checkpoints",
    "faiss_index",
    "parent_lookup.json",
    ".cache",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Buat folder submission final dan ZIP bersih tanpa .git atau scratch."
    )
    parser.add_argument(
        "--student-name",
        required=True,
        help="Nama siswa final. Contoh: Adi-Tama atau Adi_Tama.",
    )
    return parser.parse_args()


def build_folder_name(student_name: str) -> str:
    cleaned = student_name.strip().replace(" ", "-")
    if not cleaned:
        raise ValueError("student-name tidak boleh kosong.")
    return f"PGABL_{cleaned}"


def ensure_source_files_exist() -> None:
    missing = []
    for source_name in SOURCE_NOTEBOOKS:
        if not (ROOT / source_name).exists():
            missing.append(source_name)
    for relative_path in COPY_FILES + COPY_DIRS:
        if not (ROOT / relative_path).exists():
            missing.append(relative_path)
    if missing:
        raise FileNotFoundError(
            "File sumber submission tidak lengkap:\n- " + "\n- ".join(missing)
        )


def copy_submission_tree(stage_dir: Path, folder_name: str) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)

    for relative_path in COPY_FILES:
        source = ROOT / relative_path
        target = stage_dir / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    for relative_dir in COPY_DIRS:
        source_dir = ROOT / relative_dir
        target_dir = stage_dir / relative_dir
        shutil.copytree(
            source_dir,
            target_dir,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(*EXCLUDED_NAMES),
        )

    for source_name, target_template in SOURCE_NOTEBOOKS.items():
        source = ROOT / source_name
        target_name = target_template.format(folder_name=folder_name)
        shutil.copy2(source, stage_dir / target_name)

    rewrite_readme(stage_dir / "README.md", folder_name)


def rewrite_readme(readme_path: Path, folder_name: str) -> None:
    content = readme_path.read_text(encoding="utf-8")
    replacements = {
        "PGABL_Vincent_Nuridzati_Adittama/": f"{folder_name}/",
        "Fine-tuning_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb": f"Fine-tuning_submission_{folder_name}.ipynb",
        "RAG_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb": f"RAG_submission_{folder_name}.ipynb",
        "GRPO_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb": f"GRPO_submission_{folder_name}.ipynb",
    }
    for old, new in replacements.items():
        content = content.replace(old, new)
    readme_path.write_text(content, encoding="utf-8")


def create_zip_archive(stage_dir: Path) -> Path:
    archive_base = DIST_DIR / stage_dir.name
    archive_path = Path(
        shutil.make_archive(
            base_name=str(archive_base),
            format="zip",
            root_dir=str(DIST_DIR),
            base_dir=stage_dir.name,
        )
    )
    return archive_path


def main() -> int:
    args = parse_args()
    folder_name = build_folder_name(args.student_name)
    ensure_source_files_exist()

    DIST_DIR.mkdir(parents=True, exist_ok=True)
    stage_dir = DIST_DIR / folder_name
    if stage_dir.exists():
        shutil.rmtree(stage_dir)

    archive_path = DIST_DIR / f"{folder_name}.zip"
    if archive_path.exists():
        archive_path.unlink()

    copy_submission_tree(stage_dir, folder_name)
    zip_path = create_zip_archive(stage_dir)

    print("Package submission selesai.")
    print(f"Folder staging : {stage_dir}")
    print(f"File zip       : {zip_path}")
    print("Isi ZIP tidak menyertakan .git, scratch, .env, outputs, models, checkpoints, atau cache.")
    print("Sebelum kirim, pastikan output notebook, link Hugging Face, dan 4 PDF sudah final.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

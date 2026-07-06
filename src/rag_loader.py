from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


def validate_pdf_directory(pdf_dir: str | Path) -> list[Path]:
    directory = Path(pdf_dir)
    if not directory.exists():
        raise FileNotFoundError(
            f"Folder PDF tidak ditemukan: {directory}. Cari placeholder TODO_USER_INPUT."
        )

    pdf_paths = sorted(directory.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(
            f"Tidak ada PDF di {directory}. Tambahkan 4 PDF UU lebih dulu."
        )
    if len(pdf_paths) < 4:
        raise ValueError(
            f"PDF baru {len(pdf_paths)} file. Requirement minimal 4 PDF UU."
        )
    return pdf_paths


def load_legal_pdfs(pdf_dir: str | Path):
    from langchain_community.document_loaders import PyPDFLoader

    pdf_paths = validate_pdf_directory(pdf_dir)
    documents = []
    for pdf_path in pdf_paths:
        loader = PyPDFLoader(str(pdf_path))
        loaded_pages = loader.load()
        documents.extend(enrich_document_metadata(loaded_pages, pdf_path))
    return documents


def enrich_document_metadata(documents: Iterable, pdf_path: str | Path):
    source_path = Path(pdf_path)
    document_id = source_path.stem.lower().replace(" ", "_")
    title = source_path.stem.replace("_", " ").replace("-", " ").strip()
    loaded_at = datetime.now(timezone.utc).isoformat()

    enriched = []
    for index, document in enumerate(documents):
        metadata = dict(document.metadata)
        metadata.update(
            {
                "source": source_path.name,
                "page": int(metadata.get("page", 0)),
                "document_id": document_id,
                "document_title": title,
                "doc_type": "UU/Regulation",
                "chunk_id": metadata.get("chunk_id", f"{document_id}-raw-{index}"),
                "parent_id": metadata.get("parent_id"),
                "loaded_at": loaded_at,
            }
        )
        document.metadata = metadata
        enriched.append(document)
    return enriched

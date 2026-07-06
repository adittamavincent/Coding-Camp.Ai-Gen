from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass
class AppConfig:
    project_root: Path
    hf_token: str | None
    wandb_api_key: str | None
    hf_model_repo: str
    model_name: str
    rag_pdf_dir: Path
    vector_db_dir: Path
    wandb_project: str
    system_prompt: str
    parent_chunk_size: int = 2000
    parent_chunk_overlap: int = 250
    child_chunk_size: int = 500
    child_chunk_overlap: int = 80
    semantic_weight: float = 0.65
    bm25_weight: float = 0.35
    k_initial: int = 5
    max_new_tokens: int = 512
    temperature: float = 0.2
    top_p: float = 0.9
    repetition_penalty: float = 1.1


def load_config(project_root: str | Path | None = None) -> AppConfig:
    root = Path(project_root or Path.cwd()).resolve()
    env_path = root / ".env"
    if env_path.exists():
        load_dotenv(env_path)
    else:
        load_dotenv()

    return AppConfig(
        project_root=root,
        hf_token=_empty_to_none(os.getenv("HF_TOKEN")),
        wandb_api_key=_empty_to_none(os.getenv("WANDB_API_KEY")),
        hf_model_repo=os.getenv(
            "HF_MODEL_REPO",
            "TODO_USER_INPUT/pgabl-legal-chatbot-ft",
        ),
        model_name=os.getenv(
            "MODEL_NAME",
            "unsloth/Qwen2.5-1.5B-bnb-4bit",
        ),
        rag_pdf_dir=(root / os.getenv("RAG_PDF_DIR", "data/rag_pdfs")).resolve(),
        vector_db_dir=(root / os.getenv("VECTOR_DB_DIR", "data/processed/faiss_index")).resolve(),
        wandb_project=os.getenv("WANDB_PROJECT", "pgabl-legal-chatbot"),
        system_prompt=(
            "Kamu adalah asisten AI berbahasa Indonesia yang membantu menjawab "
            "pertanyaan pengguna dengan jelas, akurat, dan ringkas."
        ),
    )


def require_hf_token(config: AppConfig) -> str:
    if not config.hf_token or config.hf_token == "TODO_USER_INPUT":
        raise ValueError(
            "HF_TOKEN belum diisi. Gunakan secret Colab atau file .env lokal. "
            "Cari placeholder TODO_USER_INPUT."
        )
    return config.hf_token


def require_hf_repo(config: AppConfig) -> str:
    if "TODO_USER_INPUT" in config.hf_model_repo:
        raise ValueError(
            "HF_MODEL_REPO masih placeholder. Ganti dengan repo publik Hugging Face Anda."
        )
    return config.hf_model_repo


def _empty_to_none(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None

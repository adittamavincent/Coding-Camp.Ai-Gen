from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

from langchain_core.documents import Document


def build_parent_child_chunks(
    documents: list[Document],
    parent_chunk_size: int = 2000,
    parent_chunk_overlap: int = 250,
    child_chunk_size: int = 500,
    child_chunk_overlap: int = 80,
) -> tuple[list[Document], list[Document], dict[str, Document]]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=parent_chunk_size,
        chunk_overlap=parent_chunk_overlap,
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=child_chunk_size,
        chunk_overlap=child_chunk_overlap,
    )

    parent_docs: list[Document] = []
    child_docs: list[Document] = []
    parent_lookup: dict[str, Document] = {}

    for document in documents:
        parent_chunks = parent_splitter.split_documents([document])
        for parent_index, parent_doc in enumerate(parent_chunks):
            parent_id = (
                f"{parent_doc.metadata['document_id']}"
                f"-p{parent_doc.metadata.get('page', 0)}"
                f"-parent-{parent_index}"
            )
            parent_doc.metadata["parent_id"] = parent_id
            parent_doc.metadata["chunk_id"] = parent_id
            parent_docs.append(parent_doc)
            parent_lookup[parent_id] = parent_doc

            split_children = child_splitter.split_documents([parent_doc])
            for child_index, child_doc in enumerate(split_children):
                child_id = f"{parent_id}-child-{child_index}"
                child_doc.metadata.update(
                    {
                        "parent_id": parent_id,
                        "chunk_id": child_id,
                    }
                )
                child_docs.append(child_doc)

    return parent_docs, child_docs, parent_lookup


def build_embedding_model(model_name: str = "intfloat/multilingual-e5-small"):
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_faiss_vectorstore(child_docs: list[Document], embedding_model: Any):
    from langchain_community.vectorstores import FAISS

    return FAISS.from_documents(child_docs, embedding_model)


def save_faiss_vectorstore(vectorstore: Any, save_dir: str | Path) -> None:
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(save_path))


def build_bm25_retriever(child_docs: list[Document], k: int = 5):
    from langchain_community.retrievers import BM25Retriever

    retriever = BM25Retriever.from_documents(child_docs)
    retriever.k = k
    return retriever


def build_ensemble_retriever(
    vectorstore: Any,
    child_docs: list[Document],
    semantic_weight: float = 0.65,
    bm25_weight: float = 0.35,
    k_initial: int = 5,
):
    from langchain.retrievers import EnsembleRetriever

    semantic_retriever = vectorstore.as_retriever(search_kwargs={"k": k_initial})
    bm25_retriever = build_bm25_retriever(child_docs, k=k_initial)
    return EnsembleRetriever(
        retrievers=[semantic_retriever, bm25_retriever],
        weights=[semantic_weight, bm25_weight],
    )


def retrieve_parent_contexts(
    query: str,
    ensemble_retriever: Any,
    parent_lookup: dict[str, Document],
    k_initial: int = 5,
) -> list[Document]:
    raw_hits = ensemble_retriever.invoke(query)
    ordered_parents: OrderedDict[str, Document] = OrderedDict()
    for doc in raw_hits[:k_initial]:
        parent_id = doc.metadata["parent_id"]
        if parent_id not in ordered_parents and parent_id in parent_lookup:
            ordered_parents[parent_id] = parent_lookup[parent_id]
    return list(ordered_parents.values())


def serialize_parent_lookup(parent_lookup: dict[str, Document], save_path: str | Path) -> None:
    payload = {
        parent_id: {
            "page_content": document.page_content,
            "metadata": document.metadata,
        }
        for parent_id, document in parent_lookup.items()
    }
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def build_hyde_queries(question: str) -> list[str]:
    return [
        f"Hipotetis jawaban legal 1: {question}",
        f"Hipotetis jawaban legal 2: {question}",
    ]


def simple_rerank(query: str, documents: list[Document]) -> list[tuple[float, Document]]:
    query_terms = set(query.lower().split())
    scored = []
    for document in documents:
        doc_terms = set(document.page_content.lower().split())
        overlap = len(query_terms & doc_terms)
        denominator = max(len(query_terms), 1)
        score = overlap / denominator
        scored.append((score, document))
    return sorted(scored, key=lambda item: item[0], reverse=True)

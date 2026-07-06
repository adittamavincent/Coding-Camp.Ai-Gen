"""Reference snippets for RAG notebook cells."""

PDF_VALIDATION_CELL = """
from src.rag_loader import validate_pdf_directory

pdf_paths = validate_pdf_directory("data/rag_pdfs")
print([path.name for path in pdf_paths])
"""

RETRIEVAL_CELL = """
docs = retrieve_parent_contexts(
    query="Apa saja hak pekerja terkait lembur?",
    ensemble_retriever=ensemble_retriever,
    parent_lookup=parent_lookup,
)
print(len(docs))
"""

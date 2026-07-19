from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


RAG_PROMPT_TEMPLATE = """Kamu adalah asisten legal internal berbahasa Indonesia.
Jawab hanya berdasarkan konteks dokumen resmi yang diberikan.
Jangan mengarang pasal, angka, atau ketentuan yang tidak ada di konteks.
Jika konteks tidak cukup, katakan bahwa informasi tidak ditemukan dalam dokumen.
Gunakan bahasa Indonesia yang jelas dan ringkas.
Sertakan sitasi sumber setelah jawaban.

Konteks:
{context}

Pertanyaan:
{question}

Jawaban:
"""


def normalize_hf_repo_ref(value: str) -> str:
    cleaned = value.strip().strip("`").strip().strip("'").strip('"')
    cleaned = cleaned.removeprefix("https://huggingface.co/")
    cleaned = cleaned.removeprefix("http://huggingface.co/")
    cleaned = cleaned.strip("/")
    if not cleaned:
        raise ValueError("Repo Hugging Face belum valid.")
    return cleaned


def load_generation_model(repo_or_model_name: str):
    model_ref = normalize_hf_repo_ref(repo_or_model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_ref)
    model = AutoModelForCausalLM.from_pretrained(
        model_ref,
        torch_dtype="auto",
        device_map="auto",
    )
    return tokenizer, model


def read_model_repo_from_file(file_path: str | Path) -> str:
    value = Path(file_path).read_text(encoding="utf-8").strip()
    if not value:
        raise ValueError(
            "link_huggingface.txt belum valid."
        )
    return normalize_hf_repo_ref(value)


def build_rag_prompt(question: str, context_docs: list[Any]) -> str:
    context = "\n\n".join(
        f"[{index + 1}] {document.page_content}" for index, document in enumerate(context_docs)
    )
    return RAG_PROMPT_TEMPLATE.format(context=context, question=question)


def generate_answer(
    question: str,
    context_docs: list[Any],
    tokenizer: Any,
    model: Any,
    temperature: float = 0.2,
    top_p: float = 0.9,
    max_new_tokens: int = 512,
    repetition_penalty: float = 1.1,
) -> str:
    if not context_docs:
        return (
            "Berdasarkan dokumen yang tersedia, saya belum menemukan dasar yang cukup "
            "untuk menjawab secara pasti."
        )

    prompt = build_rag_prompt(question, context_docs)
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        chat_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        chat_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    encoded = tokenizer(chat_prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(
            **encoded,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = tokenizer.decode(output[0], skip_special_tokens=True)
    if "assistant\n" in generated:
        answer = generated.split("assistant\n")[-1].strip()
    else:
        answer = generated[len(chat_prompt) :].strip() if generated.startswith(chat_prompt) else generated.strip()
    if not answer:
        answer = (
            "Berdasarkan dokumen yang tersedia, saya belum menemukan dasar yang cukup "
            "untuk menjawab secara pasti."
        )
    return f"{answer}\n\n{format_citations(context_docs)}"


def format_citations(documents: list[Any]) -> str:
    citations = []
    for document in documents:
        metadata = document.metadata
        page = int(metadata.get("page", 0)) + 1
        citations.append(
            f"[{metadata.get('source', 'unknown')}, halaman {page}, "
            f"chunk_id {metadata.get('chunk_id', 'unknown')}]"
        )
    return "Sumber: " + "; ".join(citations)

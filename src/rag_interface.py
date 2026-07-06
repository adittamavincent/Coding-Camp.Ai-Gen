from __future__ import annotations

from typing import Any, Callable


def build_gradio_interface(answer_fn: Callable[[str], str]):
    import gradio as gr

    with gr.Blocks() as demo:
        gr.Markdown("# Legal RAG Chatbot")
        question = gr.Textbox(
            label="Pertanyaan",
            placeholder="Contoh: Apa saja hak pekerja terkait lembur?",
            lines=3,
        )
        answer = gr.Markdown(label="Jawaban")
        submit = gr.Button("Kirim")
        submit.click(fn=answer_fn, inputs=question, outputs=answer)
    return demo


def interactive_loop(answer_fn: Callable[[str], str], quit_words: set[str] | None = None) -> None:
    quit_words = quit_words or {"exit", "quit", "selesai"}
    while True:
        question = input("Tanya hukum > ").strip()
        if question.lower() in quit_words:
            print("Loop dihentikan.")
            break
        print(answer_fn(question))


def make_answer_function(
    ensemble_retriever: Any,
    parent_lookup: dict[str, Any],
    tokenizer: Any,
    model: Any,
    generator_fn: Callable[..., str],
    retriever_fn: Callable[..., list[Any]],
) -> Callable[[str], str]:
    def answer_fn(question: str) -> str:
        docs = retriever_fn(
            query=question,
            ensemble_retriever=ensemble_retriever,
            parent_lookup=parent_lookup,
        )
        return generator_fn(question, docs, tokenizer, model)

    return answer_fn

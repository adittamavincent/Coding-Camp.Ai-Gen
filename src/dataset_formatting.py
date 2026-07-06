from __future__ import annotations

from typing import Any


def normalize_alpaca_row(row: dict[str, Any]) -> dict[str, str]:
    instruction = _clean_text(row.get("instruction"))
    input_text = _clean_text(row.get("input"))
    output_text = _clean_text(row.get("output") or row.get("response") or row.get("answer"))

    if not instruction:
        instruction = input_text
        input_text = ""

    if not instruction:
        raise ValueError(f"Row tidak punya instruction/input yang valid: {row}")
    if not output_text:
        raise ValueError(f"Row tidak punya output/response/answer yang valid: {row}")

    return {
        "instruction": instruction,
        "input": input_text,
        "output": output_text,
    }


def build_messages(
    row: dict[str, Any],
    system_prompt: str,
) -> list[dict[str, str]]:
    normalized = normalize_alpaca_row(row)
    user_content = normalized["instruction"]
    if normalized["input"]:
        user_content = f"{user_content}\n\nKonteks tambahan:\n{normalized['input']}"

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": normalized["output"]},
    ]


def apply_chat_template_with_fallback(
    tokenizer: Any,
    messages: list[dict[str, str]],
) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception:
            pass

    return manual_chatml_template(messages)


def format_row_to_text(
    row: dict[str, Any],
    tokenizer: Any,
    system_prompt: str,
) -> dict[str, Any]:
    messages = build_messages(row, system_prompt)
    text = apply_chat_template_with_fallback(tokenizer, messages)
    normalized = normalize_alpaca_row(row)
    return {
        **row,
        **normalized,
        "messages": messages,
        "text": text,
    }


def preview_dataset_row(dataset: Any, index: int = 0) -> dict[str, Any]:
    row = dataset[index]
    return {
        "available_columns": list(row.keys()),
        "row": row,
    }


def manual_chatml_template(messages: list[dict[str, str]]) -> str:
    sections: list[str] = []
    for message in messages:
        role = message["role"].strip().lower()
        content = message["content"].strip()
        sections.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    return "\n".join(sections)


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()

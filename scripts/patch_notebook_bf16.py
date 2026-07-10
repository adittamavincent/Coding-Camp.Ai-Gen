"""
Patch Fine-tuning_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb
with the BF16 GradScaler fix for Tesla T4 (CUDA 7.5).

Changes applied:
  1. Import patch_model_for_fp16 and safe_max_grad_norm from src.trainer_compat
  2. Add max_grad_norm=safe_max_grad_norm() to TrainingArguments kwargs
  3. Replace the manual BF16 cast block with patch_model_for_fp16(model)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "Fine-tuning_submission_PGABL_Vincent_Nuridzati_Adittama.ipynb"


def join_source(lines: list[str]) -> str:
    return "".join(lines)


def split_source(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def patch_import_cell(source: str) -> str:
    old = "from src.utils import get_device_info, safe_json_print, set_seed"
    new = (
        "from src.utils import get_device_info, safe_json_print, set_seed\n"
        "from src.trainer_compat import patch_model_for_fp16, safe_max_grad_norm"
    )
    if "patch_model_for_fp16" in source:
        print("  [skip] import already patched")
        return source
    if old not in source:
        print(f"  [warn] could not find import line:\n    {old!r}")
        return source
    return source.replace(old, new, 1)


def patch_training_args_cell(source: str) -> str:
    if "safe_max_grad_norm" in source:
        print("  [skip] max_grad_norm already patched")
        return source
    old = "        load_best_model_at_end=False,"
    new = (
        "        load_best_model_at_end=False,\n"
        "        # Disable grad-clip on non-BF16 GPUs (T4 etc.) to avoid\n"
        "        # GradScaler.unscale_() NotImplementedError on BF16 bnb tensors.\n"
        "        max_grad_norm=safe_max_grad_norm(),"
    )
    if old not in source:
        print(f"  [warn] could not find insertion point:\n    {old!r}")
        return source
    return source.replace(old, new, 1)


def patch_model_builder_cell(source: str) -> str:
    if "patch_model_for_fp16" in source:
        print("  [skip] model builder already patched")
        return source

    old_block = (
        "    if torch.cuda.is_available() and not cuda_supports_bf16():\n"
        "        converted = 0\n"
        "        for param in model.parameters():\n"
        "            if param.requires_grad and param.dtype == torch.bfloat16:\n"
        "                param.data = param.data.to(torch.float16)\n"
        "                converted += 1\n"
        "        if converted:\n"
        "            print(f\"Converted {converted} trainable BF16 tensors to FP16 for this GPU.\")\n"
        "\n"
        "    return model, tokenizer"
    )
    new_block = (
        "    # Casts LoRA params + bnb Linear4bit compute_dtype to FP16 on non-BF16 GPUs.\n"
        "    model = patch_model_for_fp16(model)\n"
        "\n"
        "    return model, tokenizer"
    )

    if old_block in source:
        return source.replace(old_block, new_block, 1)

    # Fallback: flexible regex
    pattern = (
        r"    if torch\.cuda\.is_available\(\) and not cuda_supports_bf16\(\):\n"
        r"        converted = 0\n"
        r"(?:.*\n)*?        if converted:\n"
        r"            print\(.*?\)\n"
        r"\n"
        r"    return model, tokenizer"
    )
    m = re.search(pattern, source)
    if m:
        return source[: m.start()] + new_block + source[m.end() :]

    print("  [error] could not find the BF16 cast block to replace")
    return source


def find_cell_with(cells: list[dict], substring: str) -> int | None:
    for i, cell in enumerate(cells):
        if cell.get("cell_type") == "code":
            src = join_source(cell.get("source", []))
            if substring in src:
                return i
    return None


def main() -> int:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cells = nb["cells"]
    patched = False

    idx = find_cell_with(cells, "from src.utils import get_device_info")
    if idx is not None:
        print(f"Cell {idx}: patching imports...")
        src = join_source(cells[idx]["source"])
        new_src = patch_import_cell(src)
        if new_src != src:
            cells[idx]["source"] = split_source(new_src)
            patched = True
    else:
        print("[warn] Could not find import cell")

    idx = find_cell_with(cells, "def build_training_args(")
    if idx is not None:
        print(f"Cell {idx}: patching build_training_args...")
        src = join_source(cells[idx]["source"])
        new_src = patch_training_args_cell(src)
        if new_src != src:
            cells[idx]["source"] = split_source(new_src)
            patched = True
    else:
        print("[warn] Could not find build_training_args cell")

    idx = find_cell_with(cells, "def build_model_and_tokenizer(")
    if idx is not None:
        print(f"Cell {idx}: patching build_model_and_tokenizer...")
        src = join_source(cells[idx]["source"])
        new_src = patch_model_builder_cell(src)
        if new_src != src:
            cells[idx]["source"] = split_source(new_src)
            patched = True
    else:
        print("[warn] Could not find build_model_and_tokenizer cell")

    if not patched:
        print("Nothing to patch – notebook already up to date.")
        return 0

    NOTEBOOK_PATH.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nPatched: {NOTEBOOK_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

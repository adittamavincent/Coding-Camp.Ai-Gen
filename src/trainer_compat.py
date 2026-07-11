from __future__ import annotations

import inspect
from typing import Any

import torch


def build_sft_trainer(
    *,
    sft_trainer_cls: Any,
    model: Any,
    tokenizer: Any,
    train_dataset: Any,
    eval_dataset: Any,
    training_args: Any,
    max_seq_length: int,
) -> Any:
    signature = inspect.signature(sft_trainer_cls.__init__)
    params = signature.parameters
    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )
    if "dataset_text_field" in params:
        trainer_kwargs["dataset_text_field"] = "text"
    if "max_seq_length" in params:
        trainer_kwargs["max_seq_length"] = max_seq_length
    if "dataset_num_proc" in params:
        trainer_kwargs["dataset_num_proc"] = 2
    if "packing" in params:
        trainer_kwargs["packing"] = False
    if "processing_class" in params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in params:
        trainer_kwargs["tokenizer"] = tokenizer

    while True:
        try:
            return sft_trainer_cls(**trainer_kwargs)
        except TypeError as exc:
            msg = str(exc)
            if "unexpected keyword argument" not in msg:
                raise
            bad_key = msg.split("'")[-2]
            if bad_key not in trainer_kwargs:
                raise
            print(f"Drop unsupported SFTTrainer arg: {bad_key}")
            trainer_kwargs.pop(bad_key)


def _cuda_supports_bf16() -> bool:
    """Return True only when the current GPU natively supports BFloat16."""
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 8 and torch.cuda.is_bf16_supported()


def patch_model_for_fp16(model: Any) -> Any:
    """Cast BF16 artefacts to FP16 so the FP16 AMP GradScaler works on T4.

    Root cause
    ----------
    Tesla T4 (CUDA compute capability 7.5) does not support BFloat16.
    ``bitsandbytes`` 4-bit layers store their compute dtype as BF16 by
    default (even when the outer model dtype is FP16).  When PyTorch's
    ``GradScaler.unscale_()`` iterates over gradient tensors it calls
    ``_amp_foreach_non_finite_check_and_unscale_cuda`` which is **not**
    implemented for BF16 on CUDA < 8.0 → ``NotImplementedError``.

    This function:
    1. Casts every trainable (LoRA) parameter from BF16 → FP16.
    2. Patches every ``bnb.nn.Linear4bit`` module's ``compute_dtype``
       and ``quant_state.dtype`` to FP16 so forward passes don't produce
       BF16 intermediate tensors that bleed into gradient buffers.
    """
    if not (torch.cuda.is_available() and not _cuda_supports_bf16()):
        return model  # BF16-capable GPU – nothing to do

    # 1. Trainable LoRA adapters
    converted = 0
    for param in model.parameters():
        if param.requires_grad:
            if param.dtype == torch.bfloat16:
                param.data = param.data.to(torch.float16)
                converted += 1
            # Force any incoming BF16 gradients to FP16 to prevent GradScaler crash
            param.register_hook(lambda grad: grad.to(torch.float16) if grad is not None and grad.dtype == torch.bfloat16 else grad)
    if converted:
        print(f"[patch_model_for_fp16] Converted {converted} trainable BF16 params → FP16.")

    # 2. bitsandbytes 4-bit compute dtype
    try:
        import bitsandbytes as bnb  # noqa: PLC0415

        bnb_patched = 0
        for module in model.modules():
            if isinstance(module, bnb.nn.Linear4bit):
                if getattr(module, "compute_dtype", None) == torch.bfloat16:
                    module.compute_dtype = torch.float16
                    bnb_patched += 1
                qs = getattr(getattr(module, "weight", None), "quant_state", None)
                if qs is not None and getattr(qs, "dtype", None) == torch.bfloat16:
                    qs.dtype = torch.float16
                    bnb_patched += 1
        if bnb_patched:
            print(f"[patch_model_for_fp16] Patched {bnb_patched} bnb Linear4bit layers → FP16 compute dtype.")
    except Exception as exc:  # noqa: BLE001
        print(f"[patch_model_for_fp16] Warning: could not patch bnb compute dtype: {exc}")

    return model


def safe_max_grad_norm(default: float = 1.0) -> float:
    """Return 0.0 on non-BF16 GPUs (T4 etc.) to skip the broken clip_grad_norm path.

    When ``fp16=True`` is used on a GPU that lacks native BF16 support,
    ``accelerate.Accelerator.clip_grad_norm_`` calls ``unscale_gradients()``
    which internally calls ``GradScaler.unscale_()`` – this crashes with
    ``NotImplementedError`` if any gradient tensor is BF16.  Setting
    ``max_grad_norm=0`` causes the HuggingFace Trainer to skip
    ``_clip_grad_norm`` entirely (the check is ``if max_grad_norm > 0``),
    avoiding the crash.  Unsloth + QLoRA gradients are stable without
    explicit clipping.
    """
    if torch.cuda.is_available() and not _cuda_supports_bf16():
        return 0.0
    return default
